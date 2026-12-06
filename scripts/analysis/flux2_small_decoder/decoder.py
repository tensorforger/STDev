"""Standalone FLUX.2 (small) decoder in plain PyTorch with controllable GroupNorm statistics, for analysis and fine-tuning.

Keys follow the diffusers layout of the ComfyUI file `flux2-vae_small.safetensors`.
"""
from typing import Callable

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn


class StatsNorm(nn.GroupNorm):
    """GroupNorm whose statistics can be recorded or replaced (mode set on the module)."""

    def __init__(self, channels: int, name: str = "") -> None:
        super().__init__(32, channels, eps=1e-6)
        self.name = name
        self.mode = "normal"
        self.recorded: tuple[torch.Tensor, torch.Tensor] | None = None
        self.hook: Callable[["StatsNorm", torch.Tensor], torch.Tensor] | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.hook is not None:
            return self.hook(self, x)
        if self.mode == "record":
            b, c, h, w = x.shape
            grouped = x.float().view(b, 32, -1)
            self.recorded = (grouped.mean(-1), grouped.var(-1, unbiased=False))
        if self.mode == "fixed" and self.recorded is not None:
            b, c, h, w = x.shape
            mean, var = self.recorded
            grouped = x.float().view(b, 32, -1)
            out = (grouped - mean[..., None]) * torch.rsqrt(var[..., None] + self.eps)
            out = out.view(b, c, h, w) * self.weight[None, :, None, None] + self.bias[None, :, None, None]
            return out.to(x.dtype)
        return super().forward(x)


class ResnetBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, name: str) -> None:
        super().__init__()
        self.norm1 = StatsNorm(in_channels, f"{name}.norm1")
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm2 = StatsNorm(out_channels, f"{name}.norm2")
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.conv_shortcut = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        if self.conv_shortcut is not None:
            x = self.conv_shortcut(x)
        return x + h


class Attention(nn.Module):
    def __init__(self, channels: int, name: str) -> None:
        super().__init__()
        self.group_norm = StatsNorm(channels, f"{name}.group_norm")
        self.to_q = nn.Linear(channels, channels)
        self.to_k = nn.Linear(channels, channels)
        self.to_v = nn.Linear(channels, channels)
        self.to_out = nn.ModuleList([nn.Linear(channels, channels)])
        self.enabled = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return x
        b, c, h, w = x.shape
        t = self.group_norm(x).flatten(2).transpose(1, 2)
        q, k, v = self.to_q(t), self.to_k(t), self.to_v(t)
        o = F.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None])[:, 0]
        o = self.to_out[0](o)
        return x + o.transpose(1, 2).view(b, c, h, w)


class MidBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.resnets = nn.ModuleList([ResnetBlock(channels, channels, "mid.0"), ResnetBlock(channels, channels, "mid.1")])
        self.attentions = nn.ModuleList([Attention(channels, "mid.attn")])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.resnets[0](x)
        x = self.attentions[0](x)
        return self.resnets[1](x)


class Upsampler(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))


class UpBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, upsample: bool, index: int) -> None:
        super().__init__()
        self.resnets = nn.ModuleList([ResnetBlock(in_channels if i == 0 else out_channels, out_channels, f"up{index}.{i}") for i in range(3)])
        self.upsamplers = nn.ModuleList([Upsampler(out_channels)]) if upsample else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for resnet in self.resnets:
            x = resnet(x)
        if self.upsamplers is not None:
            x = self.upsamplers[0](x)
        return x


class Decoder(nn.Module):
    def __init__(self, channels: tuple[int, ...] = (96, 192, 384, 384), latent_channels: int = 32) -> None:
        super().__init__()
        reversed_channels = list(reversed(channels))
        self.conv_in = nn.Conv2d(latent_channels, reversed_channels[0], 3, padding=1)
        self.mid_block = MidBlock(reversed_channels[0])
        blocks = []
        previous = reversed_channels[0]
        for index, width in enumerate(reversed_channels):
            blocks.append(UpBlock(previous, width, index < len(channels) - 1, index))
            previous = width
        self.up_blocks = nn.ModuleList(blocks)
        self.conv_norm_out = StatsNorm(previous, "norm_out")
        self.conv_out = nn.Conv2d(previous, 3, 3, padding=1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        args:
            z: [B, 32, h, w], raw (unnormalized, unpatchified) FLUX.2 latents after post_quant_conv input side
        returns:
            image: [B, 3, 8h, 8w], pixel_values: [-1...1] (unclamped)
        """
        x = self.conv_in(z)
        x = self.mid_block(x)
        for block in self.up_blocks:
            x = block(x)
        return self.conv_out(F.silu(self.conv_norm_out(x)))

    def norms(self) -> list[StatsNorm]:
        return [m for m in self.modules() if isinstance(m, StatsNorm)]


class FullDecoder(nn.Module):
    """post_quant_conv + decoder + the latent batch-norm statistics, as ComfyUI's AutoencoderKL with batch_norm_latent."""

    def __init__(self, channels: tuple[int, ...] = (96, 192, 384, 384)) -> None:
        super().__init__()
        self.post_quant_conv = nn.Conv2d(32, 32, 1)
        self.decoder = Decoder(channels)
        self.register_buffer("bn_mean", torch.zeros(128))
        self.register_buffer("bn_var", torch.ones(128))

    def unnormalize(self, latents: torch.Tensor) -> torch.Tensor:
        """
        args:
            latents: [B, 128, H, W], ComfyUI FLUX.2 latents (normalized, 2x2 patchified)
        returns:
            latents: [B, 32, 2H, 2W]
        """
        latents = latents * torch.sqrt(self.bn_var.view(1, -1, 1, 1) + 1e-4) + self.bn_mean.view(1, -1, 1, 1)
        b, c, h, w = latents.shape
        latents = latents.view(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3)
        return latents.reshape(b, c // 4, h * 2, w * 2)

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        """
        args:
            latents: [B, 128, H, W] ComfyUI latents
        returns:
            image: [B, 3, 16H, 16W], pixel_values: [-1...1]
        """
        return self.decoder(self.post_quant_conv(self.unnormalize(latents)))

    def forward_raw(self, latents: torch.Tensor) -> torch.Tensor:
        """
        args:
            latents: [B, 32, h, w] unpatchified, unnormalized latents
        returns:
            image: [B, 3, 8h, 8w], pixel_values: [-1...1]
        """
        return self.decoder(self.post_quant_conv(latents))


def load_full_decoder(path: str, channels: tuple[int, ...] = (96, 192, 384, 384)) -> FullDecoder:
    state = load_file(path)
    model = FullDecoder(channels)
    own = {k: v for k, v in state.items() if k.startswith("decoder.") or k.startswith("post_quant_conv.")}
    own["bn_mean"] = state["bn.running_mean"]
    own["bn_var"] = state["bn.running_var"]
    missing, unexpected = model.load_state_dict(own, strict=False)
    assert not unexpected and not missing, (missing, unexpected)
    return model
