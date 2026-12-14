"""Inference for a self-contained pair of local Steppe encoders and a compatible decoder."""

import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from stdev.pipelines.vae.alpha import AlphaCodec, TeacherPair
from stdev.pipelines.vae.decoder import JointCodec, decode_joint, decoder_for
from stdev.pipelines.vae.model import LocalKVAE
from stdev.vaes.vae import VAE

FORMAT = "steppe_rgba_v1"
DECODER_FORMAT = "steppe_rgba_decoder_v1"
ENCODER_HALO = 24
DECODER_HALOS = {"teacher": 24, "wit": 24, "small": 16, "large": 40, "preview": 4}


def read_metadata(path: str | Path, expected: str) -> dict:
    """Validate the bundle format and decoder family before allocating model weights."""
    with safe_open(path, framework="pt", device="cpu") as source:
        metadata = json.loads(source.metadata()["stdev_steppe"])
    if metadata["format"] != expected or metadata["preset"] not in DECODER_HALOS:
        raise ValueError("Unsupported Steppe RGBA bundle")
    if expected == DECODER_FORMAT and metadata["preset"] == "teacher":
        raise ValueError("A standalone decoder must be a joint model")
    return metadata


def register_statistics(
    module: torch.nn.Module, metadata: dict, device: str | torch.device
) -> None:
    """Keep the per-channel center and scale in FP32 on the inference device."""
    center = torch.tensor(metadata["center"], dtype=torch.float32, device=device)
    scale = torch.tensor(metadata["scale"], dtype=torch.float32, device=device)
    if not center.isfinite().all() or not scale.isfinite().all() or not (scale > 0).all():
        raise ValueError("Invalid training statistics")
    module.register_buffer("center", center.view(1, 48, 1, 1, 1), persistent=False)
    module.register_buffer("scale", scale.view(1, 48, 1, 1, 1), persistent=False)


class SteppeRGBADecoder(torch.nn.Module):
    """Standalone decoder for live previews or changing decoders on saved Steppe codes."""

    def __init__(
        self,
        path_to_model: str | Path,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.metadata = read_metadata(path_to_model, DECODER_FORMAT)
        self.preset = self.metadata["preset"]
        with torch.device("meta"):
            self.decoder = decoder_for(self.preset)
        self.decoder.load_state_dict(load_file(path_to_model), strict=True, assign=True)
        self.decoder.to(device=device, dtype=dtype, memory_format=torch.channels_last)
        register_statistics(self, self.metadata, device)
        self.requires_grad_(False).eval()

    @torch.no_grad()
    def decode_raw(self, latents: torch.Tensor) -> torch.Tensor:
        """Raw [B,48,1,h,w] codes to straight FP32 [B,4,8h,8w] in [0,1] units, RGB unclipped."""
        return decode_joint(self.decoder, latents.to(self.center.device))

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Standardized [B,48,1,h,w] to straight FP32 [B,4,8h,8w] in [0,1] units, RGB unclipped."""
        if latents.ndim != 5 or latents.shape[1:3] != (48, 1):
            raise ValueError("Expected 32 RGB codes followed by 16 opacity codes")
        raw = latents.to(device=self.center.device, dtype=torch.float32) * self.scale + self.center
        return decode_joint(self.decoder, raw)

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        """Standardized [B,48,1,h,w] to straight FP32 [B,4,8h,8w] in [0,1] units, RGB unclipped."""
        return self.decode(latents)


class SteppeRGBAVAE(VAE):
    """48-channel straight RGBA VAE with explicit raw and channel-standardized interfaces."""

    NAME = "steppe_rgba"

    def __init__(
        self,
        path_to_model: str | Path,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__(
            pixel_channels=4,
            latent_channels=48,
            spatial_compression=8,
            temporal_compression=1,
            is_video=False,
        )
        self.metadata = read_metadata(path_to_model, FORMAT)
        self.preset = self.metadata["preset"]
        with torch.device("meta"):
            rgb, alpha = LocalKVAE(), AlphaCodec()
            if self.preset == "teacher":
                self.model = TeacherPair(rgb, alpha)
            else:
                self.model = JointCodec(rgb.encoder, alpha.encoder, decoder_for(self.preset))
        self.model.load_state_dict(load_file(path_to_model), strict=True, assign=True)
        self.model.to(device=device, dtype=dtype, memory_format=torch.channels_last)
        register_statistics(self, self.metadata, device)
        self.requires_grad_(False).eval()

    @torch.no_grad()
    def encode_raw(self, pixels: torch.Tensor) -> torch.Tensor:
        """Straight RGBA [B,4,H,W] in [0,1] to raw FP32 [B,48,1,H/8,W/8] posterior means."""
        if pixels.ndim != 4 or pixels.shape[1] != 4 or pixels.shape[2] % 8 or pixels.shape[3] % 8:
            raise ValueError("Expected RGBA with dimensions divisible by eight")
        return self.model.encode(pixels.to(device=self.device, dtype=torch.float32))

    @torch.no_grad()
    def decode_raw(self, latents: torch.Tensor) -> torch.Tensor:
        """Raw [B,48,1,h,w] means to straight FP32 [B,4,8h,8w] in [0,1] units, RGB unclipped."""
        if latents.ndim != 5 or latents.shape[1:3] != (48, 1):
            raise ValueError("Expected raw 32+16 image latents")
        return self.model.decode(latents.to(device=self.device, dtype=torch.float32))

    @torch.no_grad()
    def with_opaque_alpha(self, rgb: torch.Tensor) -> torch.Tensor:
        """Append the actual all-opaque code to raw [B,32,1,h,w] RGB, yielding raw [B,48,1,h,w]."""
        if rgb.ndim != 5 or rgb.shape[1:3] != (32, 1):
            raise ValueError("Expected raw 32-channel image latents")
        batch, _, _, height, width = rgb.shape
        mask = torch.ones(batch, 1, 8 * height, 8 * width, device=self.device)
        opacity = (
            self.model.alpha.encode(mask)
            if self.preset == "teacher"
            else self.model.encode_alpha(mask)
        )
        return torch.cat((rgb.to(device=self.device, dtype=torch.float32), opacity), dim=1)

    def _encode(self, pixels: torch.Tensor) -> torch.Tensor:
        """Straight [B,4,1,H,W] in [0,1] to standardized FP32 [B,48,1,H/8,W/8]."""
        return (self.encode_raw(pixels.squeeze(2)) - self.center) / self.scale

    def _decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Standardized [B,48,1,h,w] to straight FP32 [B,4,1,8h,8w] in [0,1] units."""
        return self.decode_raw(latents * self.scale + self.center).unsqueeze(2)

    @torch.no_grad()
    def encode_tiled(self, pixels: torch.Tensor, core: int = 512) -> torch.Tensor:
        """Straight [B,4,H,W] to standardized [B,48,1,H/8,W/8] using aligned pixel cores."""
        return self._tiled(pixels, core, encode=True)

    @torch.no_grad()
    def decode_tiled(self, latents: torch.Tensor, core: int = 512) -> torch.Tensor:
        """Standardized [B,48,1,h,w] to straight [B,4,8h,8w] in [0,1] units, RGB unclipped."""
        return self._tiled(latents, core, encode=False)

    def _tiled(self, values: torch.Tensor, core: int, encode: bool) -> torch.Tensor:
        """Map [B,4,H,W] pixels and [B,48,1,H/8,W/8] means using only exact interior tiles."""
        if core < 64 or core % 64:
            raise ValueError("Core size must be a positive multiple of 64 pixels")
        if encode and (values.shape[-2] % 8 or values.shape[-1] % 8):
            raise ValueError("Image dimensions must be divisible by eight")
        source, target = (8, 1) if encode else (1, 8)
        height, width = values.shape[-2] // source, values.shape[-1] // source
        if not height or not width:
            raise ValueError("Empty spatial axes")
        halo = ENCODER_HALO if encode else DECODER_HALOS[self.preset]
        transform = self.encode if encode else self.decode
        size = core // 8
        channels = (48, 1) if encode else (4,)
        result = torch.empty(
            values.shape[0],
            *channels,
            height * target,
            width * target,
            device=self.device,
            dtype=torch.float32,
        )
        for top in range(0, height, size):
            for left in range(0, width, size):
                bottom, right = min(top + size, height), min(left + size, width)
                y, x = max(0, top - halo), max(0, left - halo)
                tile = transform(
                    values[
                        ...,
                        y * source : (bottom + halo) * source,
                        x * source : (right + halo) * source,
                    ]
                )
                result[..., top * target : bottom * target, left * target : right * target] = tile[
                    ...,
                    (top - y) * target : (bottom - y) * target,
                    (left - x) * target : (right - x) * target,
                ]
        return result
