"""Local paired initialization from KVAE-2D-3.0.

Image blocks adapted from the vendored stdev.vaes.kvae_image_model,
originally https://github.com/kandinskylab/kvae, MIT license, Copyright Kandinsky Lab.
"""

import hashlib
from pathlib import Path

import torch
import torch.nn.functional as functional
from safetensors.torch import load_file
from torch import nn

from stdev.paths import MODELS_DIRECTORY, TRAINING_DATA_DIRECTORY

WINDOW = 8
UPSTREAM = MODELS_DIRECTORY / "KVAE-2D-3.0" / "model.safetensors"
CALIBRATION = TRAINING_DATA_DIRECTORY / "ar09_kvae_calibration" / "moments.pt"
UPSTREAM_DIGEST = "be67268c2cb18a2f720f05602c9ff826aaa1ed19c99d4a8611f9b6999bcbb401"
CALIBRATION_DIGEST = "1d2291d92a26f98517959b2a775538bb81010aea8dea0ef9f571f1c786b81da9"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_file(path: Path, expected: str) -> None:
    if digest(path) != expected:
        raise ValueError(f"Unexpected digest for {path}")


class ChannelAffine(nn.Module):
    """Collapse calibrated first and second moments into trainable per-channel constants."""

    def __init__(self, source: nn.GroupNorm, stats: torch.Tensor | None) -> None:
        """Source group norm and optional training population moments [2,32]."""
        super().__init__()
        self.weight = nn.Parameter(torch.ones_like(source.weight))
        self.bias = nn.Parameter(torch.zeros_like(source.bias))
        if stats is not None:
            center, square = stats
            per_group = len(source.weight) // source.num_groups
            scale = (square - center.square() + source.eps).rsqrt()
            with torch.no_grad():
                self.weight.copy_(source.weight * scale.repeat_interleave(per_group))
                self.bias.copy_(source.bias - self.weight * center.repeat_interleave(per_group))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Pointwise affine transform of [B,C,H,W] features, preserving shape and dtype."""
        return torch.addcmul(
            self.bias.to(features.dtype)[None, :, None, None],
            self.weight.to(features.dtype)[None, :, None, None],
            features,
        )


NUM_GROUPS = 32
NORM_EPS = 1e-6


class DecoderSpatialNorm2D(nn.Module):
    requires_zq = True

    def __init__(self, in_channels: int, zq_channels: int) -> None:
        super().__init__()
        self.norm_layer = nn.GroupNorm(
            num_channels=in_channels,
            num_groups=min(NUM_GROUPS, in_channels),
            eps=NORM_EPS,
            affine=True,
        )
        self.conv_y = nn.Conv2d(zq_channels, in_channels, kernel_size=1)
        self.conv_b = nn.Conv2d(zq_channels, in_channels, kernel_size=1)

    def forward(self, features: torch.Tensor, zq: torch.Tensor) -> torch.Tensor:
        """[B,C,H,W] features, [B,32,h,w] latents to modulated features of the same shape."""
        batch, channels, height, width = features.shape
        rows, cols = zq.shape[-2:]
        vertical, horizontal = height // rows, width // cols
        assert height == rows * vertical and width == cols * horizontal
        bias = self.conv_b(zq)[:, :, :, None, :, None]
        scale = self.conv_y(zq)[:, :, :, None, :, None]
        value = self.norm_layer(features).reshape(batch, channels, rows, vertical, cols, horizontal)
        return torch.addcmul(bias, value, scale).reshape(batch, channels, height, width)


def make_group_norm(num_channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(
        num_channels=num_channels,
        num_groups=min(NUM_GROUPS, num_channels),
        eps=NORM_EPS,
        affine=True,
    )


def make_replicate_conv(in_channels: int, out_channels: int) -> nn.Conv2d:
    return nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, padding_mode="replicate")


def apply_norm(norm: nn.Module, features: torch.Tensor, zq: torch.Tensor | None) -> torch.Tensor:
    """[B,C,H,W] features, optional [B,32,h,w] codes to features of the same shape."""
    return norm(features, zq=zq) if getattr(norm, "requires_zq", False) else norm(features)


class ResnetBlock2D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, zq_channels: int | None = None) -> None:
        """
        zq_channels: None for group norm, otherwise decoder spatial norm conditioned on the latent
        """
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.nonlinearity = nn.SiLU()
        make_norm = (
            make_group_norm
            if zq_channels is None
            else lambda channels: DecoderSpatialNorm2D(channels, zq_channels)
        )
        self.norm1 = make_norm(in_channels)
        self.conv1 = make_replicate_conv(in_channels, out_channels)
        self.norm2 = make_norm(out_channels)
        self.conv2 = make_replicate_conv(out_channels, out_channels)
        if in_channels != out_channels:
            self.nin_shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, features: torch.Tensor, zq: torch.Tensor | None = None) -> torch.Tensor:
        """[B,C,H,W] features, optional [B,32,h,w] latent to [B,D,H,W] features."""
        hidden = self.conv1(self.nonlinearity(apply_norm(self.norm1, features, zq)))
        hidden = self.conv2(self.nonlinearity(apply_norm(self.norm2, hidden, zq)))
        if self.in_channels != self.out_channels:
            features = self.nin_shortcut(features)
        return features + hidden


class SpatialSelfAttention2D(nn.Module):
    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.norm = make_group_norm(in_channels)
        self.window = WINDOW
        self.q = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.k = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.v = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.proj_out = nn.Conv2d(in_channels, in_channels, kernel_size=1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Windowed local attention on [B,C,H,W] features, preserving shape and dtype."""
        batch, channels, height, width = features.shape
        if not self.window:
            tokens = self.norm(features)
            query, key, value = (
                layer(tokens).flatten(2).transpose(1, 2).unsqueeze(1)
                for layer in (self.q, self.k, self.v)
            )
            attended = functional.scaled_dot_product_attention(query, key, value)
            return features + self.proj_out(
                attended.squeeze(1).transpose(1, 2).reshape_as(features)
            )
        grid = self.window
        rows, cols = (height + grid - 1) // grid, (width + grid - 1) // grid
        bottom, right = rows * grid - height, cols * grid - width
        values = self.norm(features)
        if bottom or right:
            values = functional.pad(values, (0, right, 0, bottom), mode="replicate")

        def project(layer: nn.Module) -> torch.Tensor:
            """Return [B*rows*cols,1,grid*grid,C] projected window tokens."""
            result = layer(values).reshape(batch, channels, rows, grid, cols, grid)
            return result.permute(0, 2, 4, 3, 5, 1).reshape(-1, 1, grid * grid, channels)

        attended = functional.scaled_dot_product_attention(
            project(self.q), project(self.k), project(self.v)
        )
        placed = attended.view(batch, rows, cols, grid, grid, channels).transpose(2, 3)
        update = placed.reshape(batch, rows * grid, cols * grid, channels)[:, :height, :width]
        return features + self.proj_out(update.movedim(3, 1))


class MidBlock2D(nn.Module):
    """Residual blocks with attention between adjacent blocks."""

    def __init__(self, channels: int, num_res_blocks: int, zq_channels: int | None = None) -> None:
        super().__init__()
        self.block_1 = ResnetBlock2D(channels, channels, zq_channels)
        for index in range(1, num_res_blocks):
            self.add_module(f"attn_{index}", SpatialSelfAttention2D(channels))
            self.add_module(f"block_{index + 1}", ResnetBlock2D(channels, channels, zq_channels))

    def forward(self, features: torch.Tensor, zq: torch.Tensor | None = None) -> torch.Tensor:
        """[B,C,H,W] features, optional [B,32,h,w] latent to [B,D,H,W] features."""
        for layer in self.children():
            features = (
                layer(features, zq=zq) if isinstance(layer, ResnetBlock2D) else layer(features)
            )
        return features


class PXSUpsample(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.spatial_conv = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1, padding_mode="reflect"
        )
        self.linear = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """[B,C,H,W] input to [B,C,Hs,Ws] features after 2× resampling."""
        enlarged = functional.interpolate(features, scale_factor=2, mode="nearest")
        return self.linear(self.spatial_conv(enlarged) + enlarged)


class PXSDownsample(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.spatial_conv = nn.Conv2d(
            channels, channels, kernel_size=3, stride=2, padding=1, padding_mode="reflect"
        )
        self.linear = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """[B,C,H,W] input to [B,C,Hs,Ws] features after 2× resampling."""
        averaged = functional.avg_pool2d(features, 2)
        return self.linear(self.spatial_conv(features) + averaged)


class Encoder2D(nn.Module):
    def __init__(
        self,
        channels: int,
        channel_multipliers: tuple[int, ...],
        num_res_blocks: int,
        latent_channels: int,
        num_mid_res_blocks: int,
    ) -> None:
        super().__init__()
        self.num_resolutions = len(channel_multipliers)
        self.nonlinearity = nn.SiLU()
        self.conv_in = nn.Conv2d(3, channels, kernel_size=3, padding=1)
        input_multipliers = (channel_multipliers[0], *channel_multipliers)
        self.down = nn.ModuleList()
        for level in range(self.num_resolutions):
            block_in = channels * input_multipliers[level]
            block_out = channels * channel_multipliers[level]
            down = nn.Module()
            down.block = nn.ModuleList(
                ResnetBlock2D(block_in if index == 0 else block_out, block_out)
                for index in range(num_res_blocks)
            )
            if level < self.num_resolutions - 1:
                down.downsample = PXSDownsample(block_out)
            self.down.append(down)
        self.mid = MidBlock2D(block_out, num_mid_res_blocks)
        self.norm_out = make_group_norm(block_out)
        self.conv_out = nn.Conv2d(block_out, 2 * latent_channels, kernel_size=3, padding=1)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        """[B,3,H,W] RGB in [-1,1] to [B,64,H/8,W/8] posterior parameters."""
        features = self.conv_in(pixels)
        for level, down in enumerate(self.down):
            for block in down.block:
                features = block(features)
            if level < self.num_resolutions - 1:
                features = down.downsample(features)
        features = self.mid(features)
        return self.conv_out(self.nonlinearity(self.norm_out(features)))


class Decoder2D(nn.Module):
    def __init__(
        self,
        channels: int,
        channel_multipliers: tuple[int, ...],
        num_res_blocks: int,
        latent_channels: int,
        num_mid_res_blocks: int,
        mid_spatial_norm: bool,
    ) -> None:
        super().__init__()
        self.num_resolutions = len(channel_multipliers)
        self.nonlinearity = nn.SiLU()
        block_in = channels * channel_multipliers[-1]
        self.conv_in = make_replicate_conv(latent_channels, block_in)
        self.mid = MidBlock2D(
            block_in, num_mid_res_blocks, latent_channels if mid_spatial_norm else None
        )
        self.up = nn.ModuleList()
        for level in reversed(range(self.num_resolutions)):
            block_out = channels * channel_multipliers[level]
            up = nn.Module()
            up.block = nn.ModuleList()
            for _ in range(num_res_blocks + 1):
                up.block.append(ResnetBlock2D(block_in, block_out, latent_channels))
                block_in = block_out
            if level != 0:
                up.upsample = PXSUpsample(block_in)
            self.up.insert(0, up)
        self.norm_out = DecoderSpatialNorm2D(block_in, latent_channels)
        self.conv_out = make_replicate_conv(block_in, 3)

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        """[B,32,h,w] raw latents to [B,3,8h,8w] RGB on the unclipped [-1,1] scale."""
        features = self.mid(self.conv_in(latents), zq=latents)
        for level in reversed(range(self.num_resolutions)):
            for block in self.up[level].block:
                features = block(features, latents)
            if level != 0:
                features = self.up[level].upsample(features)
        return self.conv_out(self.nonlinearity(self.norm_out(features, latents)))


class LocalKVAE(nn.Module):
    """Match the original projections and spatial modulation while bounding the support."""

    def __init__(self, pretrained: bool = False, *, tiny: bool = False) -> None:
        super().__init__()
        width, codes = (8, 4) if tiny else (128, 32)
        self.encoder = Encoder2D(width, (1, 2, 4, 4), 2, codes, 2)
        self.decoder = Decoder2D(width, (1, 2, 4, 4), 2, codes, 2, mid_spatial_norm=False)
        if pretrained:
            verify_file(UPSTREAM, UPSTREAM_DIGEST)
            verify_file(CALIBRATION, CALIBRATION_DIGEST)
            weights = load_file(UPSTREAM)
            self.load_state_dict(weights, strict=True)
            stats = torch.load(
                CALIBRATION,
                weights_only=True,
                map_location="cpu",
            )
        else:
            stats = {}
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                layer.padding_mode = "zeros"
        norms = [
            (name, layer) for name, layer in self.named_modules() if isinstance(layer, nn.GroupNorm)
        ]
        assert len(norms) == 52
        for name, layer in norms:
            self.set_submodule(name, ChannelAffine(layer, stats[name] if pretrained else None))
        assert not any(
            isinstance(layer, (nn.GroupNorm, nn.BatchNorm2d)) for layer in self.modules()
        )

    def posterior(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """RGB [B,3,H,W] in [-1,1] to raw means and log variances [B,32,H/8,W/8]."""
        mean, log_variance = self.encoder(image).float().chunk(2, dim=1)
        return mean, log_variance.clamp(-18, 2)

    def reconstruct(self, latents: torch.Tensor) -> torch.Tensor:
        """[B,32,h,w] raw codes to [B,3,8h,8w] RGB on the unclipped [-1,1] scale."""
        return self.decoder(latents)

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Signed RGB [B,3,H,W] to sampled reconstruction and [B,32,H/8,W/8] Gaussian parameters."""
        mean, log_variance = self.posterior(image)
        codes = mean + torch.randn_like(mean) * (0.5 * log_variance).exp()
        return self.reconstruct(codes).float(), mean, log_variance

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        """RGB [B,3,H,W] in [0,1] to raw FP32 means [B,32,1,H/8,W/8]."""
        image = pixels.mul(2).sub(1).to(self.encoder.conv_in.weight.dtype)
        return self.posterior(image)[0].unsqueeze(2)

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Raw [B,32,1,h,w] to unclamped RGB [B,3,8h,8w] in [0,1] units."""
        codes = latents.squeeze(2).to(self.decoder.conv_in.weight.dtype)
        return self.reconstruct(codes).float().add(1).mul(0.5)


def frozen_encoder(tiny: bool = False) -> Encoder2D:
    """The training-only KVAE anchor uses global attention and the original padding."""
    width, codes = (8, 4) if tiny else (128, 32)
    anchor = Encoder2D(width, (1, 2, 4, 4), 2, codes, 2)
    anchor.mid.attn_1.window = 0
    if not tiny:
        weights = load_file(UPSTREAM)
        anchor.load_state_dict(
            {
                key.removeprefix("encoder."): value
                for key, value in weights.items()
                if key.startswith("encoder.")
            },
            strict=True,
        )
    return anchor.requires_grad_(False).eval()
