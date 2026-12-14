"""Evaluate 0037 without further training using the reversible shoulder 03125 curve. Derived from 0037."""

import hashlib
import json
from pathlib import Path

import torch
from interface import (
    Autoencoder,
    Experiment,
    LocalKVAE,
)
from torch import nn

from stdev.paths import TRAINING_DATA_DIRECTORY, research_run_directory

SEED = 0
SOURCE_MODEL = "0037"
SOURCE_HASH = "9a3d13339fdf6ae9966275105e2a10e2e84e2fe3b67f654b9a74cd4b5b03b627"
SECONDS = 0
PAIRED_STEPS = 0
SIZE = 256
BATCH = 4
OPAQUE = 2
SPLIT = True
EXTRA = 16
ENCODER_FLOW = "none"
DECODER_FLOW = "none"
PERCEPTUAL = "none"
PREVIOUS = "0133"
FROZEN = True
ALPHA_RATE = 5e-6
KL_WEIGHT = 0.0001
ALPHA_WEIGHT = 1.0
HIDDEN_RANDOM = 0.0
BASIS = "raw"
CURVE = "shoulder_03125"
JOIN = 0.03125


def to_gray(alpha: torch.Tensor) -> torch.Tensor:
    """[B,1,H,W] signed opacity to signed grayscale in [-1,1], keeping the input dtype."""
    x = alpha.float().clamp(-1, 1)
    edge = x.sign() * (1 - 2 * (JOIN * (1 - JOIN) * (1 - x.abs())).sqrt())
    value = torch.where(x.abs() <= (1 - 2 * JOIN) / (1 - JOIN), x * (1 - JOIN), edge)
    return value.to(alpha.dtype)


def to_alpha(gray: torch.Tensor) -> torch.Tensor:
    """[B,1,H,W] grayscale values to bounded signed opacity, returned as FP32."""
    y = gray.float().clamp(-1, 1)
    edge = y.sign() * (1 - (1 - y.abs()).square() / (4 * JOIN * (1 - JOIN)))
    return torch.where(y.abs() <= 1 - 2 * JOIN, y / (1 - JOIN), edge)


PROJECTION = True
NONLINEAR = False
HIDDEN = 64


class Projection(nn.Module):
    """A local channel map with optional zero-initialized nonlinear residual."""

    def __init__(self, source: int, target: int) -> None:
        super().__init__()
        self.linear = nn.Conv2d(source, target, 1)
        self.residual = None
        if NONLINEAR:
            self.residual = nn.Sequential(
                nn.Conv2d(source, HIDDEN, 1), nn.SiLU(), nn.Conv2d(HIDDEN, target, 1)
            )
            nn.init.zeros_(self.residual[-1].weight)
            nn.init.zeros_(self.residual[-1].bias)

    @torch.no_grad()
    def initialize(self, matrix: torch.Tensor) -> None:
        """Initialize from a [target,source] FP32 channel map with zero offset."""
        assert matrix.shape == self.linear.weight.shape[:2]
        self.linear.weight[:, :, 0, 0].copy_(matrix)
        self.linear.bias.zero_()

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """[B,source,h,w] channels to [B,target,h,w] with no spatial mixing."""
        values = self.linear(features)
        if self.residual is not None:
            values = values + self.residual(features)
        return values


class GaussianProjection(nn.Module):
    """Learn a narrower Gaussian posterior on the full grayscale encoder outputs."""

    def __init__(self) -> None:
        super().__init__()
        self.mean = Projection(32, EXTRA)
        self.log_variance = nn.Conv2d(32, EXTRA, 1)

    @torch.no_grad()
    def initialize(self, matrix: torch.Tensor, correction: torch.Tensor) -> None:
        """Initialize from [K,32] orthonormal rows and [K] fitted marginal log variance offsets."""
        self.mean.initialize(matrix)
        self.log_variance.weight[:, :, 0, 0].copy_(matrix.square())
        self.log_variance.bias.copy_(correction)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """[B,64,h,w] raw means and log variances to [B,2K,h,w] raw posterior parameters."""
        mean, logvar = features.chunk(2, dim=1)
        return torch.cat((self.mean(mean), self.log_variance(logvar)), dim=1)


class AlphaCodec(LocalKVAE):
    """Retain the complete 32-channel grayscale model with an independent trainable bottleneck."""

    def __init__(self, pretrained: bool) -> None:
        super().__init__()
        assert 0 < EXTRA < 32
        if pretrained:
            prior = (
                research_run_directory("ar09_vae", "run_" + PREVIOUS) / "checkpoints" / "model.pt"
            )
            self.load_state_dict(
                torch.load(prior, map_location="cpu", weights_only=True, mmap=True)
            )
        reduce = GaussianProjection()
        expand = Projection(EXTRA, 32)
        if pretrained:
            record = torch.load(
                TRAINING_DATA_DIRECTORY / "ar10_gray_0133" / "basis.pt",
                map_location="cpu",
                weights_only=True,
            )
            assert (
                record["weights"]
                == "385f2e47bee090ec9f808ac88976d12107d02836f911b454bcb8997b55d856b3"
            )
            matrix = record["raw"]["basis"][:EXTRA]
            correction = record["raw"]["bias_correction"][:EXTRA]
            reduce.initialize(matrix, correction)
            expand.initialize(matrix.T.contiguous())
        self.encoder = nn.Sequential(self.encoder, reduce)
        self.decoder = nn.Sequential(expand, self.decoder)

    def encode(self, alpha: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Signed [B,1,H,W] to raw means and log variances [B,K,H/8,W/8]."""
        return self.posterior(
            to_gray(alpha).expand(-1, 3, -1, -1).contiguous(memory_format=torch.channels_last)
        )

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """Raw [B,K,h,w] codes to signed [B,1,8h,8w] opacity in [-1,1]."""
        return to_alpha(self.gray(codes))

    def gray(self, codes: torch.Tensor) -> torch.Tensor:
        """Raw [B,K,h,w] codes to unclamped signed [B,1,8h,8w] grayscale."""
        decoded = self.reconstruct(codes.contiguous(memory_format=torch.channels_last))
        return decoded.float().mean(1, keepdim=True)


class TransparentKVAE(Autoencoder):
    """Fixed independent RGB and opacity weights with reversible opacity coordinates."""

    def __init__(self, pretrained: bool = False) -> None:
        super().__init__()
        assert SPLIT and PREVIOUS and FROZEN and ENCODER_FLOW == DECODER_FLOW == "none"
        self.rgb = LocalKVAE()
        if pretrained:
            path = (
                research_run_directory("ar09_vae", "run_" + PREVIOUS) / "checkpoints" / "model.pt"
            )
            self.rgb.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        self.rgb.requires_grad_(False)
        self.alpha = AlphaCodec(pretrained)
        self.latent_channels = 32 + EXTRA
        self.separate = True

    @property
    def original(self) -> set[int]:
        return {id(p) for p in self.rgb.parameters()}

    def posterior(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Signed straight RGBA [B,4,H,W] to raw mean and log variance [B,32+K,H/8,W/8]."""
        mean, logvar = self.rgb.posterior(
            image[:, :3].contiguous(memory_format=torch.channels_last)
        )
        extra, variance = self.alpha.encode(image[:, 3:])
        return torch.cat((mean, extra), 1), torch.cat((logvar, variance), 1)

    def reconstruct(self, latents: torch.Tensor) -> torch.Tensor:
        """Raw samples [B,32+K,h,w] to unclamped signed straight RGBA [B,4,8h,8w]."""
        rgb = self.rgb.reconstruct(latents[:, :32].contiguous(memory_format=torch.channels_last))
        alpha = self.alpha.decode(latents[:, 32:])
        return torch.cat((rgb.float(), alpha), 1)


class Run(Experiment):
    def get_name(self) -> str:
        return Path(__file__).stem

    def build(self) -> TransparentKVAE:
        return TransparentKVAE().requires_grad_(False)

    def train(self, smoke_mode: bool = False) -> None:
        """Register a verified reference to the original immutable checkpoint without training."""
        folder = self.directory(smoke_mode)
        target = folder / "checkpoints" / "model.pt"
        target.parent.mkdir(exist_ok=True, parents=True)
        source = (
            research_run_directory("ar10_rgba", "run_" + SOURCE_MODEL) / "checkpoints" / "model.pt"
        )
        with source.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == SOURCE_HASH
        network = self.build()
        state = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
        network.load_state_dict(state, strict=True)
        assert not any(p.requires_grad for p in network.parameters())
        assert not any(
            isinstance(m, (nn.GroupNorm, nn.InstanceNorm2d, nn.BatchNorm2d))
            for m in network.modules()
        )
        if target.exists():
            assert target.samefile(source)
        else:
            target.hardlink_to(source)
        count = sum(p.numel() for p in network.parameters())
        report = dict(
            reference=True,
            source=SOURCE_MODEL,
            sha256=SOURCE_HASH,
            curve=CURVE,
            seconds=0.0,
            steps=0,
            samples=0,
            snapshots=[],
            parameters=dict(original=count, new=0, trainable=0),
        )
        (folder / "train.json").write_text(json.dumps(report, indent=2))
        print(report, flush=True)
