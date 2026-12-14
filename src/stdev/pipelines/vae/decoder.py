"""Local WiT and progressive preview decoders for raw RGB and opacity codes."""

from dataclasses import dataclass

import torch
import torch.nn.functional as functional
from torch import nn

from stdev.pipelines.vae.alpha import TeacherPair, to_alpha, to_gray


@dataclass(frozen=True)
class Architecture:
    width: int
    depth: int
    middle: int
    fine: int


ARCHITECTURES = {
    "wit": Architecture(384, 4, 192, 96),
    "small": Architecture(192, 2, 96, 48),
    "large": Architecture(512, 9, 224, 112),
    "preview": Architecture(128, 0, 64, 32),
}
TEST_ARCHITECTURE = Architecture(64, 2, 32, 16)


class LocalNorm(nn.LayerNorm):
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Normalize over channels only, preserving [B,C,H,W] and dtype."""
        return super().forward(features.movedim(1, -1)).movedim(-1, 1).to(features.dtype)


class Residual(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.branch = nn.Sequential(
            LocalNorm(width),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1),
            LocalNorm(width),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Two local convolutions mapping [B,C,H,W] to features of the same shape."""
        return features + 0.2 * self.branch(features)


class Window(nn.Module):
    """Shift by zero padding to avoid wrapping features across opposite borders."""

    def __init__(self, width: int, shift: int) -> None:
        super().__init__()
        self.shift = shift
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3)
        self.project = nn.Linear(width, width)
        self.expand = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width * 3), nn.GELU())
        self.spatial = nn.Conv2d(width * 3, width * 3, 3, padding=1, groups=width * 3)
        self.reduce = nn.Linear(width * 3, width)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Shifted 8×8 attention and spatial MLP on [B,C,H,W] with C divisible by 64."""
        batch, channels, height, width = features.shape
        shift = self.shift
        source = features.movedim(1, -1)
        padded = functional.pad(
            self.norm(source), (0, 0, shift, (-width - shift) % 8, shift, (-height - shift) % 8)
        )
        rows, columns = padded.shape[1] // 8, padded.shape[2] // 8
        windows = (
            padded.view(batch, rows, 8, columns, 8, channels)
            .transpose(2, 3)
            .reshape(-1, 64, channels)
        )
        query, key, value = (
            self.qkv(windows).view(-1, 64, 3, channels // 64, 64).permute(2, 0, 3, 1, 4)
        )
        attended = functional.scaled_dot_product_attention(
            functional.rms_norm(query, (64,)), functional.rms_norm(key, (64,)), value
        )
        updates = self.project(attended.transpose(1, 2).reshape(-1, 64, channels))
        updates = updates.view(batch, rows, columns, 8, 8, channels).transpose(2, 3)
        updates = updates.reshape(batch, rows * 8, columns * 8, channels)
        hidden = source + 0.2 * updates[:, shift : shift + height, shift : shift + width]
        expanded = self.expand(hidden)
        mixed = expanded + self.spatial(expanded.movedim(-1, 1)).movedim(1, -1)
        return (hidden + 0.2 * self.reduce(mixed)).movedim(-1, 1)


class Pyramid(nn.Sequential):
    """One local WiT with subpixel output and identity-initialized latent conditioning."""

    def __init__(
        self,
        architecture: Architecture,
        inputs: int = 48,
        outputs: int = 4,
        conditioned: bool = True,
    ) -> None:
        width, depth = architecture.width, architecture.depth
        middle, fine = architecture.middle, architecture.fine
        super().__init__(
            nn.Conv2d(inputs, width, 1),
            nn.Sequential(*(Window(width, 4 * (index % 2)) for index in range(depth))),
            nn.Conv2d(width, middle * 4, 3, padding=1),
            nn.PixelShuffle(2),
            Residual(middle),
            nn.Conv2d(middle, fine * 4, 3, padding=1),
            nn.PixelShuffle(2),
            Residual(fine),
            nn.Conv2d(fine, outputs * 4, 3, padding=1),
            nn.PixelShuffle(2),
        )
        self.middle = middle
        if conditioned:
            self.condition = nn.Conv2d(inputs, 2 * (middle + fine), 1)
            nn.init.zeros_(self.condition.weight)
            nn.init.zeros_(self.condition.bias)
        else:
            self.condition = None

    @staticmethod
    def modulate(features: torch.Tensor, parameters: torch.Tensor, scale: int) -> torch.Tensor:
        """Broadcast [B,2C,h,w] bias and gain over [B,C,sh,sw] features at scale s."""
        batch, channels, height, width = features.shape
        rows, cols = parameters.shape[-2:]
        shift, gain = parameters.chunk(2, dim=1)
        tiles = features.reshape(batch, channels, rows, scale, cols, scale)
        values = torch.addcmul(
            shift[:, :, :, None, :, None], tiles, 1 + gain[:, :, :, None, :, None]
        )
        return values.reshape(batch, channels, height, width).contiguous(
            memory_format=torch.channels_last
        )

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        """[B,48,h,w] raw means to [B,4,8h,8w] signed RGB and transformed opacity."""
        if self.condition is None:
            return super().forward(codes)
        low, high = self.condition(codes).tensor_split((2 * self.middle,), dim=1)
        hidden = self[1](self[0](codes))
        middle = self[4](self.modulate(self[3](self[2](hidden)), low, 2))
        fine = self[7](self.modulate(self[6](self[5](middle)), high, 4))
        return self[9](self[8](fine))


class Preview(nn.Sequential):
    """Five convolutions and three progressive 2× shuffles as in AR9 0170."""

    def __init__(self, architecture: Architecture, inputs: int = 48, outputs: int = 4) -> None:
        width, middle, fine = architecture.width, architecture.middle, architecture.fine
        super().__init__(
            nn.Conv2d(inputs, width, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(width, 4 * middle, 3, padding=1),
            nn.PixelShuffle(2),
            nn.SiLU(),
            nn.Conv2d(middle, 4 * fine, 3, padding=1),
            nn.PixelShuffle(2),
            nn.SiLU(),
            nn.Conv2d(fine, 4 * outputs, 3, padding=1),
            nn.PixelShuffle(2),
        )


def decoder_for(preset: str, tiny: bool = False) -> nn.Module:
    architecture = TEST_ARCHITECTURE if tiny else ARCHITECTURES[preset]
    if preset == "preview":
        return Preview(architecture)
    return Pyramid(architecture)


def rgba(output: torch.Tensor) -> torch.Tensor:
    """[B,4,H,W] signed RGB and gray to FP32 straight RGBA in [0,1] units, RGB unclipped."""
    raw = output.float()
    return torch.cat((raw[:, :3], to_alpha(raw[:, 3:])), 1).add(1).mul(0.5)


def decode_joint(decoder: nn.Module, latents: torch.Tensor) -> torch.Tensor:
    """Raw [B,48,1,h,w] means to FP32 [B,4,8h,8w] straight RGBA in [0,1] units, RGB unclipped."""
    if latents.ndim != 5 or latents.shape[1:3] != (48, 1):
        raise ValueError("Expected 32 RGB codes followed by 16 opacity codes")
    codes = latents.squeeze(2).to(decoder[0].weight.dtype)
    return rgba(decoder(codes.contiguous(memory_format=torch.channels_last)))


class JointCodec(nn.Module):
    """Two independent frozen encoders with a single decoder for the concatenated code."""

    latent_channels = 48
    separate = False

    def __init__(
        self, rgb_encoder: nn.Module, alpha_encoder: nn.Module, decoder: nn.Module
    ) -> None:
        super().__init__()
        self.rgb_encoder = rgb_encoder.requires_grad_(False).eval()
        self.alpha_encoder = alpha_encoder.requires_grad_(False).eval()
        self.decoder = decoder

    @classmethod
    def from_pair(cls, pair: TeacherPair, decoder: nn.Module) -> "JointCodec":
        return cls(pair.rgb.encoder, pair.alpha.encoder, decoder)

    def encode_rgb(self, pixels: torch.Tensor) -> torch.Tensor:
        """RGB [B,3,H,W] in [0,1] to raw FP32 means [B,32,1,H/8,W/8]."""
        image = pixels.mul(2).sub(1).to(self.rgb_encoder.conv_in.weight.dtype)
        image = image.contiguous(memory_format=torch.channels_last)
        return self.rgb_encoder(image).float()[:, :32].unsqueeze(2)

    def encode_alpha(self, pixels: torch.Tensor) -> torch.Tensor:
        """Opacity [B,1,H,W] in [0,1] to raw FP32 means [B,16,1,H/8,W/8]."""
        image = pixels.mul(2).sub(1).to(self.alpha_encoder[0].conv_in.weight.dtype)
        gray = to_gray(image).expand(-1, 3, -1, -1).contiguous(memory_format=torch.channels_last)
        return self.alpha_encoder(gray).float()[:, :16].unsqueeze(2)

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        """Straight RGBA [B,4,H,W] in [0,1] to raw FP32 means [B,48,1,H/8,W/8]."""
        if pixels.ndim != 4 or pixels.shape[1] != 4 or pixels.shape[2] % 8 or pixels.shape[3] % 8:
            raise ValueError("Expected straight RGBA with both dimensions divisible by eight")
        return torch.cat((self.encode_rgb(pixels[:, :3]), self.encode_alpha(pixels[:, 3:])), 1)

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Raw [B,48,1,h,w] to straight [B,4,8h,8w] FP32 RGBA in [0,1] units."""
        return decode_joint(self.decoder, latents)
