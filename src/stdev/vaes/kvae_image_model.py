"""
Inference-only copy of the 2D image model of KVAE 3.0 (https://github.com/kandinskylab/kvae, MIT license,
Copyright Kandinsky Lab), reduced to the modules used by KVAE-2D-3.0. Module names match the released checkpoint.
The single head bottleneck attention is computed with `scaled_dot_product_attention` (same math as the original).
"""

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as functional
from safetensors.torch import load_file

NUM_GROUPS = 32
NORM_EPS = 1e-6


class DecoderSpatialNorm2D(nn.Module):
    requires_zq = True

    def __init__(self, in_channels: int, zq_channels: int) -> None:
        super().__init__()
        self.norm_layer = nn.GroupNorm(num_channels=in_channels, num_groups=NUM_GROUPS, eps=NORM_EPS, affine=True)
        self.conv_y = nn.Conv2d(zq_channels, in_channels, kernel_size=1)
        self.conv_b = nn.Conv2d(zq_channels, in_channels, kernel_size=1)

    def forward(self, features: torch.Tensor, zq: torch.Tensor) -> torch.Tensor:
        zq = functional.interpolate(zq, size=features.shape[2:], mode="nearest")
        return self.norm_layer(features) * self.conv_y(zq) + self.conv_b(zq)


def make_group_norm(num_channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(num_channels=num_channels, num_groups=NUM_GROUPS, eps=NORM_EPS, affine=True)


def make_replicate_conv(in_channels: int, out_channels: int) -> nn.Conv2d:
    return nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, padding_mode="replicate")


def apply_norm(norm: nn.Module, features: torch.Tensor, zq: torch.Tensor | None) -> torch.Tensor:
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
            make_group_norm if zq_channels is None else lambda channels: DecoderSpatialNorm2D(channels, zq_channels)
        )
        self.norm1 = make_norm(in_channels)
        self.conv1 = make_replicate_conv(in_channels, out_channels)
        self.norm2 = make_norm(out_channels)
        self.conv2 = make_replicate_conv(out_channels, out_channels)
        if in_channels != out_channels:
            self.nin_shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, features: torch.Tensor, zq: torch.Tensor | None = None) -> torch.Tensor:
        hidden = self.conv1(self.nonlinearity(apply_norm(self.norm1, features, zq)))
        hidden = self.conv2(self.nonlinearity(apply_norm(self.norm2, hidden, zq)))
        if self.in_channels != self.out_channels:
            features = self.nin_shortcut(features)
        return features + hidden


class SpatialSelfAttention2D(nn.Module):
    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.norm = make_group_norm(in_channels)
        self.q = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.k = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.v = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.proj_out = nn.Conv2d(in_channels, in_channels, kernel_size=1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        normalized = self.norm(features)
        batch_size, channels, height, width = features.shape
        query, key, value = (
            projection(normalized).flatten(2).transpose(1, 2).unsqueeze(1)  # [B, 1, H*W, C]
            for projection in (self.q, self.k, self.v)
        )
        if query.shape[-2] > 32768:
            hidden = torch.cat(
                [
                    functional.scaled_dot_product_attention(part, key, value)
                    for part in query.split(4096, dim=-2)
                ],
                dim=-2,
            )
        else:
            hidden = functional.scaled_dot_product_attention(query, key, value)
        hidden = hidden.squeeze(1).transpose(1, 2).reshape(batch_size, channels, height, width)
        return features + self.proj_out(hidden)


class MidBlock2D(nn.Module):
    """Residual blocks with attention between adjacent blocks."""

    def __init__(self, channels: int, num_res_blocks: int, zq_channels: int | None = None) -> None:
        super().__init__()
        self.block_1 = ResnetBlock2D(channels, channels, zq_channels)
        for index in range(1, num_res_blocks):
            self.add_module(f"attn_{index}", SpatialSelfAttention2D(channels))
            self.add_module(f"block_{index + 1}", ResnetBlock2D(channels, channels, zq_channels))

    def forward(self, features: torch.Tensor, zq: torch.Tensor | None = None) -> torch.Tensor:
        for layer in self.children():
            features = layer(features, zq=zq) if isinstance(layer, ResnetBlock2D) else layer(features)
        return features


class PXSUpsample(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.shuffle = nn.PixelShuffle(2)
        self.spatial_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, padding_mode="reflect")
        self.linear = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        shuffled = self.shuffle(features.repeat_interleave(4, dim=1))
        convolved = self.spatial_conv(functional.interpolate(features, scale_factor=2, mode="nearest"))
        return self.linear(convolved + shuffled)


class PXSDownsample(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.unshuffle = nn.PixelUnshuffle(2)
        self.spatial_conv = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1, padding_mode="reflect")
        self.linear = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        batch_size, channels, height, width = features.shape
        unshuffled = self.unshuffle(features)  # [B, 4C, H/2, W/2]
        averaged = unshuffled.view(batch_size, channels, 4, height // 2, width // 2).mean(dim=2)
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
                ResnetBlock2D(block_in if index == 0 else block_out, block_out) for index in range(num_res_blocks)
            )
            if level < self.num_resolutions - 1:
                down.downsample = PXSDownsample(block_out)
            self.down.append(down)
        self.mid = MidBlock2D(block_out, num_mid_res_blocks)
        self.norm_out = make_group_norm(block_out)
        self.conv_out = nn.Conv2d(block_out, 2 * latent_channels, kernel_size=3, padding=1)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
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
        self.mid = MidBlock2D(block_in, num_mid_res_blocks, latent_channels if mid_spatial_norm else None)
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
        features = self.mid(self.conv_in(latents), zq=latents)
        for level in reversed(range(self.num_resolutions)):
            for block in self.up[level].block:
                features = block(features, latents)
            if level != 0:
                features = self.up[level].upsample(features)
        return self.conv_out(self.nonlinearity(self.norm_out(features, latents)))


class KVAEImage(nn.Module):
    """
    args (encode): pixels [B, 3, H, W] in [-1...1], H and W divisible by 8
    returns (encode): posterior mode [B, 32, H/8, W/8]; decode: [B, 3, H, W] in about [-1...1]
    """

    def __init__(self, config: dict) -> None:
        super().__init__()
        if config["double_z"] is not True or config["act_fn"] != "swish" or config["encoder_mid_norm"] != "group_norm":
            raise ValueError(f"Unsupported KVAE image config {config}")
        channel_multipliers = tuple(config["ch_mult"])
        self.encoder = Encoder2D(
            config["channels"],
            channel_multipliers,
            config["num_enc_blocks"],
            config["z_channels"],
            config["num_mid_res_blocks"],
        )
        self.decoder = Decoder2D(
            config["channels"],
            channel_multipliers,
            config["num_dec_blocks"],
            config["z_channels"],
            config["num_mid_res_blocks"],
            mid_spatial_norm=config["decoder_mid_norm"] == "decoder_spatial_norm",
        )

    @classmethod
    def from_directory(cls, directory: str | Path) -> "KVAEImage":
        directory = Path(directory)
        model = cls(json.loads((directory / "config.json").read_text()))
        model.load_state_dict(load_file(directory / "model.safetensors"), strict=True)
        return model

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        return self.encoder(pixels).chunk(2, dim=1)[0]

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        return self.decoder(latents)
