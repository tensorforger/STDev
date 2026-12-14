"""Frozen two-copy reference, AR09 0133 for straight color and 0133 again for grayscale alpha."""

import hashlib
import json
from pathlib import Path

import torch
from interface import Autoencoder, Experiment, LocalKVAE
from torch import nn

from stdev.paths import research_run_directory

SEED = 0
SECONDS = 0
PAIRED_STEPS = 0
SPLIT = True
EXTRA = 32
ENCODER_FLOW = "none"
DECODER_FLOW = "none"
PERCEPTUAL = "none"
PREVIOUS = "0133"
FROZEN = True
KL_WEIGHT = 0.0001


def checkpoint() -> Path:
    return research_run_directory("ar09_vae", "run_" + PREVIOUS) / "checkpoints" / "model.pt"


class AlphaCodec(LocalKVAE):
    """Treat opacity as a grayscale image, retaining the complete pretrained Gaussian posterior."""

    def encode(self, alpha: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Signed [B,1,H,W] to raw means and log variances [B,32,H/8,W/8]."""
        return self.posterior(
            alpha.expand(-1, 3, -1, -1).contiguous(memory_format=torch.channels_last)
        )

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """Raw [B,32,h,w] codes to signed [B,1,8h,8w] opacity by averaging before any clamp."""
        decoded = self.reconstruct(codes.contiguous(memory_format=torch.channels_last))
        return decoded.float().mean(1, keepdim=True)


class TransparentKVAE(Autoencoder):
    """Two initially identical local VAEs, with disjoint parameters and independent codes."""

    def __init__(self, pretrained: bool = False) -> None:
        super().__init__()
        self.rgb = LocalKVAE()
        self.alpha = AlphaCodec()
        self.latent_channels = 32 + EXTRA
        self.separate = True
        if pretrained:
            state = torch.load(checkpoint(), map_location="cpu", weights_only=True, mmap=True)
            self.rgb.load_state_dict(state)
            self.alpha.load_state_dict(state)
        self.rgb.requires_grad_(False)
        self.alpha.requires_grad_(False)

    @property
    def original(self) -> set[int]:
        return {id(p) for p in self.rgb.parameters()}

    def posterior(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Signed straight [B,4,H,W] to raw mean and log variance [B,64,H/8,W/8]."""
        color, spread = self.rgb.posterior(
            image[:, :3].contiguous(memory_format=torch.channels_last)
        )
        extra, logvar = self.alpha.encode(image[:, 3:])
        return torch.cat((color, extra), 1), torch.cat((spread, logvar), 1)

    def reconstruct(self, latents: torch.Tensor) -> torch.Tensor:
        """Raw [B,64,h,w] codes to signed unclamped [B,4,8h,8w] straight RGBA."""
        rgb = self.rgb.reconstruct(latents[:, :32].contiguous(memory_format=torch.channels_last))
        return torch.cat((rgb.float(), self.alpha.decode(latents[:, 32:])), 1)


class Run(Experiment):
    def get_name(self) -> str:
        return Path(__file__).stem

    def build(self) -> TransparentKVAE:
        return TransparentKVAE()

    def train(self, smoke_mode: bool = False) -> None:
        """Materialize an untrained reference after checking equality and disjoint storage."""
        torch.manual_seed(SEED)
        directory = self.directory(smoke_mode)
        target = directory / "checkpoints" / "model.pt"
        target.parent.mkdir(exist_ok=True, parents=True)
        assert not target.exists()
        model = TransparentKVAE(pretrained=True).eval()
        assert all(not p.requires_grad for p in model.parameters())
        assert not any(
            isinstance(m, (nn.GroupNorm, nn.InstanceNorm2d, nn.BatchNorm2d))
            for m in model.modules()
        )
        a, b = model.rgb.state_dict(), model.alpha.state_dict()
        assert a.keys() == b.keys()
        for key in a:
            assert torch.equal(a[key], b[key]) and a[key].data_ptr() != b[key].data_ptr()
        size = sum(p.numel() for p in model.rgb.parameters())
        assert sum(p.numel() for p in model.alpha.parameters()) == size == 85568323
        with checkpoint().open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        record = dict(
            reference=True,
            source=PREVIOUS,
            sha256=digest,
            seconds=0.0,
            steps=0,
            samples=0,
            snapshots=[],
            parameters=dict(original=size, new=size, trainable=0),
        )
        torch.save(model.state_dict(), target)
        (directory / "train.json").write_text(json.dumps(record, indent=2))
        print(record, flush=True)
