"""AR10 common data, 8× RGBA interface and fixed local conversion from AR09 run 0133.

The original KVAE image blocks are from https://github.com/kandinskylab/kvae,
MIT license, Copyright Kandinsky Lab. The calibration is the AR09 training split only.
"""

import json
from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from safetensors.torch import load_file
from torch import nn
from torch.utils.data import IterableDataset, get_worker_info

from stdev.paths import (
    BENCHMARK_DATA_DIRECTORY,
    DEV_DIRECTORY,
    MODELS_DIRECTORY,
    TRAINING_DATA_DIRECTORY,
    research_run_directory,
)

PHASE = Path(__file__).parent.name
NAME = "rgba_layers_v1"
TRAIN = TRAINING_DATA_DIRECTORY / NAME
TEST = BENCHMARK_DATA_DIRECTORY / NAME
DATA = TRAINING_DATA_DIRECTORY / "rgb_4klsdb_49k"
WINDOW = 8
EXCLUDED_ROWS = (24680, 26573, 28922, 33187, 34421, 42983, 49510)
torch.hub.set_dir(str(MODELS_DIRECTORY / "torch" / "hub"))


class MixedCrops(IterableDataset):
    """Match the data stream between runs, independently of latent widths and model initialization."""

    def __init__(
        self, seed: int, batch: int = 4, opaque: int = 2, random_hidden: float = 0.0
    ) -> None:
        super().__init__()
        self.seed = seed
        self.batch = batch
        self.opaque = opaque
        self.random_hidden = random_hidden
        self.shards = [np.load(path, mmap_mode="r") for path in sorted(DATA.glob("*.npy"))]
        self.ends = np.cumsum([len(x) for x in self.shards])
        assert self.ends[-1] == 49691
        self.pixels = np.load(TRAIN / "rgba.npy", mmap_mode="r")
        assets = json.loads((TRAIN / "manifest.json").read_text())["assets"]
        assert self.pixels.shape == (len(assets), 4, 256, 256, 4)
        self.groups = [
            np.array([i for i, row in enumerate(assets) if row["kind"] == kind])
            for kind in ("text", "art", "cutout", "soft", "effects", "fur")
        ]
        self.trusted = np.array([row["trusted"] for row in assets])
        self.weights = np.cumsum([0.25, 0.18, 0.12, 0.15, 0.05, 0.25])

    def __iter__(self) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield straight [B,256,256,4] RGBA bytes and [B] full foreground confidence flags."""
        worker = get_worker_info()
        identity = worker.id if worker else 0
        rng = np.random.default_rng([self.seed, identity, 162])
        fills = np.random.default_rng([self.seed, identity, 458])
        while True:
            batch = np.full((self.batch, 256, 256, 4), 255, dtype=np.uint8)
            valid = np.ones(self.batch, dtype=bool)
            for i in range(self.opaque):
                index = rng.integers(self.ends[-1])
                while index in EXCLUDED_ROWS:
                    index = rng.integers(self.ends[-1])
                shard = self.ends.searchsorted(index, side="right")
                row = index - (self.ends[shard - 1] if shard else 0)
                top, left = rng.integers(769, size=2)
                batch[i, :, :, :3] = self.shards[shard][row, top : top + 256, left : left + 256]
            for i in range(self.opaque, self.batch):
                group = self.groups[self.weights.searchsorted(rng.random())]
                index = group[rng.integers(len(group))]
                batch[i] = self.pixels[index, rng.integers(4)]
                valid[i] = self.trusted[index]
                if self.random_hidden and fills.random() < self.random_hidden:
                    batch[i, :, :, :3][batch[i, :, :, 3] == 0] = fills.integers(
                        0, 256, size=3, dtype=np.uint8
                    )
            yield batch, valid


class Autoencoder(nn.Module):
    """Raw latent coordinates with posterior means as deterministic inference codes."""

    latent_channels: int

    def posterior(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """[B,4,H,W] straight RGBA in [-1,1] to two FP32 [B,C,H/8,W/8] parameters."""
        raise NotImplementedError

    def reconstruct(self, latents: torch.Tensor) -> torch.Tensor:
        """[B,C,h,w] raw codes to [B,4,8h,8w] straight RGBA on the [-1,1] scale."""
        raise NotImplementedError

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        """[B,4,H,W] straight RGBA in [0,1] to FP32 [B,C,1,H/8,W/8] raw means."""
        return (
            self.posterior(pixels.mul(2).sub(1).to(next(self.parameters()).dtype))[0]
            .float()
            .unsqueeze(2)
        )

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """[B,C,1,h,w] raw codes to FP32 [B,4,8h,8w] unclamped straight RGBA in [0,1] units."""
        return (
            self.reconstruct(latents.squeeze(2).to(next(self.parameters()).dtype))
            .float()
            .add(1)
            .mul(0.5)
        )


class Experiment(ABC):
    def directory(self, smoke: bool = False) -> Path:
        if smoke:
            return DEV_DIRECTORY / PHASE / self.get_name()
        return research_run_directory(PHASE, self.get_name())

    @abstractmethod
    def get_name(self) -> str: ...

    @abstractmethod
    def train(self, smoke_mode: bool = False) -> None: ...

    @abstractmethod
    def build(self) -> Autoencoder: ...

    def load(
        self,
        smoke: bool = False,
        checkpoint: str = "model.pt",
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> Autoencoder:
        model = self.build()
        state = torch.load(
            self.directory(smoke) / "checkpoints" / checkpoint,
            map_location="cpu",
            weights_only=True,
        )
        model.load_state_dict(state, strict=True)
        return model.to(device=device, dtype=dtype, memory_format=torch.channels_last).eval()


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
            num_channels=in_channels, num_groups=NUM_GROUPS, eps=NORM_EPS, affine=True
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
    return nn.GroupNorm(num_channels=num_channels, num_groups=NUM_GROUPS, eps=NORM_EPS, affine=True)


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

    def __init__(self, pretrained: bool = False) -> None:
        super().__init__()
        self.encoder = Encoder2D(128, (1, 2, 4, 4), 2, 32, 2)
        self.decoder = Decoder2D(128, (1, 2, 4, 4), 2, 32, 2, mid_spatial_norm=False)
        if pretrained:
            weights = load_file(MODELS_DIRECTORY / "KVAE-2D-3.0" / "model.safetensors")
            self.load_state_dict(weights, strict=True)
            stats = torch.load(
                TRAINING_DATA_DIRECTORY / "ar09_kvae_calibration" / "moments.pt",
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


def global_rgb_encoder(size: int) -> Encoder2D:
    """Training-only reference from the original, unconverted KVAE."""
    teacher = Encoder2D(128, (1, 2, 4, 4), 2, 32, 2)
    teacher.mid.attn_1.window = size // 8
    weights = load_file(MODELS_DIRECTORY / "KVAE-2D-3.0" / "model.safetensors")
    teacher.load_state_dict(
        {
            key.removeprefix("encoder."): tensor
            for key, tensor in weights.items()
            if key.startswith("encoder.")
        },
        strict=True,
    )
    return teacher.eval().requires_grad_(False)
