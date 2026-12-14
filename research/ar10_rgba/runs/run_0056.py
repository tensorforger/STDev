"""Replace both constant opacity rows with real layers in the eight-channel trial. Derived from 0054."""

import hashlib
import json
import math
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
from interface import (
    Autoencoder,
    Experiment,
    LocalKVAE,
    MixedCrops,
)
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from stdev.paths import TRAINING_DATA_DIRECTORY, research_run_directory

SEED = 0
SECONDS = 1800
PAIRED_STEPS = 8192
SIZE = 256
BATCH = 4
OPAQUE = 0
SPLIT = True
EXTRA = 8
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
CURVE = "shoulder_125"
JOIN = 0.125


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
    """Immutable AR09 RGB weights and an independently trained Gaussian side posterior."""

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


def digest(values: torch.Tensor) -> str:
    """SHA-256 of a contiguous CPU copy of a numerical tensor of any shape."""
    return hashlib.sha256(
        values.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
    ).hexdigest()


TAGS = ("loss", "alpha_l1", "side_kl", "alpha_norm", "extra_kl", "extra_rms")


class LayerCrops(MixedCrops):
    """Replace only the original constant-alpha rows with independent real layers."""

    def __init__(self, seed: int, batch: int, opaque: int, random_hidden: float) -> None:
        super().__init__(seed, batch, 2, random_hidden)
        assert batch == 4 and opaque in (0, 1)
        self.keep_opaque = opaque
        self.extra_layers = MixedCrops(seed + 2471, 2 - opaque, 0, random_hidden)

    def __iter__(self) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield straight [4,256,256,4] RGBA bytes and [4] full foreground confidence flags."""
        extra = iter(self.extra_layers)
        for data, flags in super().__iter__():
            data[self.keep_opaque : 2], flags[self.keep_opaque : 2] = next(extra)
            yield data, flags


class Run(Experiment):
    def get_name(self) -> str:
        return Path(__file__).stem

    def build(self) -> TransparentKVAE:
        return TransparentKVAE()

    def train(self, smoke_mode: bool = False) -> None:
        torch.manual_seed(SEED)
        directory = self.directory(smoke_mode)
        (directory / "checkpoints").mkdir(exist_ok=True, parents=True)
        dataset = LayerCrops(SEED, BATCH, OPAQUE, HIDDEN_RANDOM)
        stream = iter(
            DataLoader(
                dataset,
                batch_size=None,
                num_workers=4,
                pin_memory=True,
                multiprocessing_context="fork",
                prefetch_factor=3,
            )
        )
        with torch.cuda.stream(torch.cuda.Stream()):
            self.fit(stream, directory, smoke_mode)

    def fit(
        self, stream: Iterator[tuple[torch.Tensor, torch.Tensor]], directory: Path, smoke: bool
    ) -> None:
        """Train on [B,H,W,4] uint8 straight RGBA batches paired with [B] confidence flags."""
        layout = dict(device="cuda", memory_format=torch.channels_last)
        model = TransparentKVAE(pretrained=True).to(**layout)
        old_ids = model.original
        original = [p for p in model.parameters() if id(p) in old_ids]
        new = [p for p in model.parameters() if id(p) not in old_ids]
        assert sum(p.numel() for p in original) == 85568323
        counts = dict(
            original=sum(p.numel() for p in original),
            new=sum(p.numel() for p in new),
            trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
        )
        print("parameters", counts, flush=True)
        new_rate = torch.zeros((), device="cuda")
        groups = [dict(params=new, lr=new_rate)]
        optimizer = torch.optim.AdamW(
            groups, betas=(0.9, 0.99), weight_decay=0.01, capturable=True, fused=True
        )
        initial = {k: t.detach().clone() for k, t in model.state_dict().items()}
        pixels, _ = next(stream)
        batch = pixels.cuda()

        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
            probe = batch.permute(0, 3, 1, 2).float() / 127.5 - 1
            latent, _ = model.posterior(probe)
            check = model.reconstruct(latent)
            signature = dict(
                batch=digest(pixels),
                opaque_means=digest(latent[:OPAQUE, :32]),
                opaque_rgb=digest(check[:OPAQUE, :3]),
                initial_alpha=float(check[:, 3:].float().mean()),
            )
            assert check.isfinite().all()
            print("initial", signature, flush=True)

        additional = torch.Generator(device="cuda").manual_seed(SEED + 4089)
        tail = torch.Generator(device="cuda").manual_seed(SEED + 4090)

        def step() -> torch.Tensor:
            """Return detached CUDA FP32 scalar training diagnostics in TAGS order."""
            optimizer.zero_grad(set_to_none=True)
            image = batch.permute(0, 3, 1, 2).float() / 127.5 - 1
            with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
                mean, logvar = model.alpha.encode(image[:, 3:])
                shared = torch.randn((BATCH, 36, SIZE // 8, SIZE // 8), device="cuda")
                extension = torch.randn(
                    (BATCH, 12, SIZE // 8, SIZE // 8), device="cuda", generator=additional
                )
                tail_noise = torch.randn(
                    (BATCH, 16, SIZE // 8, SIZE // 8), device="cuda", generator=tail
                )
                noise = torch.cat((shared, extension, tail_noise), dim=1)[
                    :, : model.latent_channels
                ]
                latents = mean + noise[:, 32:] * (0.5 * logvar).exp()
                channel_kl = 0.5 * (mean.square() + logvar.exp() - logvar - 1).mean((0, 2, 3))
                kl = channel_kl.sum() / 32
                result = model.alpha.gray(latents)
                opacity = (result - to_gray(image[:, 3:])).abs().mean()
                total = ALPHA_WEIGHT * opacity + KL_WEIGHT * kl
            total.backward()
            side_norm = nn.utils.clip_grad_norm_(new, 1.0)
            optimizer.step()
            with torch.no_grad():
                return torch.stack(
                    (total, opacity, kl, side_norm, channel_kl.mean(), mean.square().mean().sqrt())
                ).detach()

        for _ in range(4):
            step()
        graph = torch.cuda.CUDAGraph()
        graph.register_generator_state(additional)
        graph.register_generator_state(tail)
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            metrics = step()
        graph.replay()
        model.load_state_dict(initial)
        del initial
        for state in optimizer.state.values():
            for tensor in state.values():
                tensor.zero_()
        torch.cuda.manual_seed(SEED + 3000)
        additional.manual_seed(SEED + 4089)
        tail.manual_seed(SEED + 4090)
        writer = None if smoke else SummaryWriter(str(directory / "tensorboard"))
        torch.cuda.synchronize()
        started = time.monotonic()
        elapsed = 0.0
        count = 0
        report = 0.0
        phase_start = None
        snapshots = []
        while elapsed < SECONDS:
            if smoke:
                decay = min(1.0, max(0.01, (1 - count / 48) * 2))
                warm = min(1.0, (count + 8) / 16)
            else:
                warm = min(1.0, (count + 8) / 160)
                decay = 1.0 - 0.4 * max(0.0, 2 * count / PAIRED_STEPS - 1)
                if phase_start is not None:
                    decay = max(0.01, 0.6 * (SECONDS - elapsed) / max(1.0, SECONDS - phase_start))
            new_rate.fill_(ALPHA_RATE * warm * decay)
            for _ in range(8):
                pixels, _ = next(stream)
                batch.copy_(pixels, non_blocking=True)
                graph.replay()
                count += 1
            torch.cuda.synchronize()
            elapsed = time.monotonic() - started
            if count == PAIRED_STEPS and not smoke:
                torch.save(model.state_dict(), directory / "checkpoints" / "matched.pt")
                phase_start = time.monotonic() - started
                snapshots.append(
                    dict(
                        steps=count,
                        seconds=elapsed,
                        save_seconds=phase_start - elapsed,
                        batch=digest(pixels),
                    )
                )
                elapsed = phase_start
            if elapsed >= report or elapsed >= SECONDS or smoke:
                values = dict(zip(TAGS, metrics.tolist(), strict=True))
                if not all(map(math.isfinite, values.values())):
                    raise FloatingPointError(values)
                print(
                    count, round(elapsed, 3), round(count * BATCH / elapsed, 2), values, flush=True
                )
                if writer:
                    for key, value in values.items():
                        writer.add_scalar("train/" + key, value, count)
                report = elapsed + 30
            if smoke and count >= 48:
                break
        if writer:
            writer.close()
        summary = dict(
            seconds=elapsed,
            steps=count,
            samples=count * BATCH,
            peak_gb=torch.cuda.max_memory_allocated() / 1e9,
            parameters=counts,
            initial=signature,
            snapshots=snapshots,
            final=values,
        )
        print(summary, flush=True)
        (directory / "train.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
        torch.save(model.state_dict(), directory / "checkpoints" / "model.pt")
