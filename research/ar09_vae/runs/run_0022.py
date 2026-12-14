"""AR09 local port of AR03 run 0016 and the Steppe FLUX.2 architecture."""

import json
import math
import time
from collections.abc import Iterator
from pathlib import Path

import torch
import torch.nn.functional as functional
from interface import Autoencoder, Crops, Experiment
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchmetrics.functional.image.lpips import _LPIPS

ENCODER = "window"
DECODER = "window"
SEED = 0
SECONDS = 1800
BATCH = 16
SIZE = 256
WIDTH = 192
LEARNING_RATE = 0.0003
KL_WEIGHT = 0.0001
PERCEPTUAL_WEIGHT = 0.25
GAN_WEIGHT = 0.01


class LocalNorm(nn.LayerNorm):
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """[B,C,H,W] features normalized over C only, preserving shape and dtype."""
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
        """[B,C,H,W] maps to the same shape with two local convolutions."""
        return features + 0.2 * self.branch(features)


class Window(nn.Module):
    """Shift by padding at two borders. Tokens never wrap around the image."""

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
        """[B,C,H,W] local attention and spatial MLP, C divisible by 64, output same shape."""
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


def trunk(kind: str) -> nn.Module:
    if kind == "conv":
        return nn.Sequential(*(Residual(WIDTH) for _ in range(2)))
    assert kind == "window"
    return nn.Sequential(*(Window(WIDTH, 4 * (index % 2)) for index in range(4)))


class PlainResidualBlock(nn.Module):
    """
    Unconditioned residual block (source encoder), zero initialized last convolution.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm_first = LocalNorm(channels)
        self.conv_first = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm_second = LocalNorm(channels)
        self.conv_second = nn.Conv2d(channels, channels, 3, padding=1)
        nn.init.zeros_(self.conv_second.weight)
        nn.init.zeros_(self.conv_second.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Preserve [B,C,H,W] with a zero-initialized local residual branch."""
        hidden = self.conv_first(functional.silu(self.norm_first(features)))
        return features + self.conv_second(functional.silu(self.norm_second(hidden)))


class SourceEncoder(nn.Module):
    """
    Learned 2x upsampling of the source latents: residual blocks at the source resolution, pixel shuffle,
    projection to the transformer width.
    """

    def __init__(
        self, channels: int, output_channels: int, num_blocks: int, input_channels: int = 32
    ) -> None:
        super().__init__()
        self.input_conv = nn.Conv2d(input_channels, channels, 3, padding=1)
        self.blocks = nn.Sequential(*(PlainResidualBlock(channels) for _ in range(num_blocks)))
        self.upsample_norm = LocalNorm(channels)
        self.upsample = nn.Conv2d(channels, 4 * channels, 3, padding=1)
        self.output = nn.Conv2d(channels, output_channels, 1)

    def forward(self, latents_source: torch.Tensor) -> torch.Tensor:
        """
        args:
            latents_source: [B, C, h, w]
        returns:
            features: [B, output_channels, 2h, 2w]
        """
        features = self.blocks(self.input_conv(latents_source))
        features = functional.pixel_shuffle(
            self.upsample(functional.silu(self.upsample_norm(features))), 2
        )
        return self.output(features)


def align_source(latents_source: torch.Tensor) -> torch.Tensor:
    """
    args:
        latents_source: [B, C, H, W]
    returns:
        latents_aligned: [B, C, 2H, 2W], bilinear
    """
    return functional.interpolate(
        latents_source, scale_factor=2, mode="bilinear", align_corners=False
    )


class DualUpsample(nn.Module):
    """Steppe bilinear stem plus a local copy of the learned low-resolution source branch."""

    def __init__(self, source: int, target: int) -> None:
        super().__init__()
        self.input_conv = nn.Conv2d(source, target, 3, padding=1)
        self.source_encoder = SourceEncoder(target, target, 2, source)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Map [B,source,h,w] to [B,target,2h,2w] using both branches."""
        return self.input_conv(align_source(features)) + self.source_encoder(features)


def cosine_basis() -> torch.Tensor:
    """Return 32 orthonormal RGB analysis filters [32,3,8,8], float32, low frequencies first."""
    channels = functional.normalize(
        torch.tensor([[1.0, 1.0, 1.0], [1.0, 0.0, -1.0], [1.0, -2.0, 1.0]])
    )
    indices = torch.arange(8).float()
    waves = functional.normalize(
        torch.cos(torch.pi * indices[:, None] * (indices[None, :] + 0.5) / 8)
    )
    coordinates = sorted(
        ((i, j) for i in range(8) for j in range(8)), key=lambda p: (sum(p), max(p))
    )
    filters = []
    for channel, count in zip(channels, (22, 6, 4), strict=True):
        for i, j in coordinates[:count]:
            filters.append(torch.einsum("c,h,w->chw", channel, waves[i], waves[j]))
    return torch.stack(filters)


class Pyramid(Autoencoder):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("basis", cosine_basis())
        self.encoder = nn.Sequential(
            nn.PixelUnshuffle(2),
            nn.Conv2d(12, 48, 3, padding=1),
            Residual(48),
            nn.Conv2d(48, 96, 4, stride=2, padding=1),
            Residual(96),
            nn.Conv2d(96, WIDTH, 4, stride=2, padding=1),
            trunk(ENCODER),
            nn.Conv2d(WIDTH, 64, 1),
        )
        torch.manual_seed(SEED + 1000)
        self.decoder = nn.Sequential(
            nn.Conv2d(32, WIDTH, 1),
            trunk(DECODER),
            DualUpsample(WIDTH, 96),
            Residual(96),
            DualUpsample(96, 48),
            Residual(48),
            nn.Conv2d(48, 12, 3, padding=1),
            nn.PixelShuffle(2),
        )

    def posterior(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """RGB [B,3,H,W] in [-1,1] to mean and log variance [B,32,H/8,W/8]."""
        mean, offset = self.encoder(image).float().chunk(2, dim=1)
        coarse = functional.conv2d(image, self.basis, stride=8)
        return coarse.float() + mean, (offset - 8).clamp(-18, 2)

    def reconstruct(self, latents: torch.Tensor) -> torch.Tensor:
        """[B,32,h,w] to unclamped RGB [B,3,8h,8w] on the [-1,1] scale."""
        coarse = functional.conv_transpose2d(latents, self.basis, stride=8)
        return coarse.float() + self.decoder(latents).float()


def discriminator() -> nn.Module:
    layers = []
    previous = 3
    for width in (48, 96, 192, 256):
        layers.append(nn.Conv2d(previous, width, 4, stride=2, padding=1))
        if previous != 3:
            layers.append(LocalNorm(width))
        layers.append(nn.LeakyReLU(0.2))
        previous = width
    return nn.Sequential(*layers, nn.Conv2d(previous, 1, 3, padding=1))


class Run(Experiment):
    def get_name(self) -> str:
        return Path(__file__).stem

    def build(self) -> Pyramid:
        return Pyramid()

    def train(self, smoke_mode: bool = False) -> None:
        torch.manual_seed(SEED)
        directory = self.directory(smoke_mode)
        checkpoints = directory / "checkpoints"
        checkpoints.mkdir(exist_ok=True, parents=True)
        stream = iter(
            DataLoader(
                Crops(SIZE, SEED, smoke_mode),
                batch_size=BATCH,
                num_workers=4,
                pin_memory=True,
                multiprocessing_context="fork",
                prefetch_factor=3,
            )
        )
        with torch.cuda.stream(torch.cuda.Stream()):
            self.fit(stream, directory, smoke_mode)

    def fit(self, stream: Iterator[torch.Tensor], directory: Path, smoke: bool) -> None:
        """Train on batches of CPU uint8 RGB [B,SIZE,SIZE,3] in [0,255]."""
        layout = {"device": "cuda", "memory_format": torch.channels_last}
        model = self.build().to(**layout)
        torch.manual_seed(SEED + 2000)
        critic = discriminator().to(**layout)
        perceptual = _LPIPS(net="vgg").requires_grad_(False).eval().to(**layout)
        print("parameters", sum(parameter.numel() for parameter in model.parameters()))
        rate, critic_rate, adversarial = [torch.zeros((), device="cuda") for _ in range(3)]
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=rate,
            betas=(0.9, 0.99),
            weight_decay=0.01,
            capturable=True,
            fused=True,
        )
        challenger = torch.optim.AdamW(
            critic.parameters(),
            lr=critic_rate,
            betas=(0.5, 0.99),
            weight_decay=0.01,
            capturable=True,
            fused=True,
        )
        torch.manual_seed(SEED + 3000)
        batch = next(stream).cuda()

        def step() -> torch.Tensor:
            """Return CUDA float32 scalars [total, L1, LPIPS, KL, GAN, hinge, norm, latent RMS]."""
            optimizer.zero_grad(set_to_none=True)
            challenger.zero_grad(set_to_none=True)
            image = batch.permute(0, 3, 1, 2).float().div(127.5).sub(1)
            with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
                mean, log_variance = model.posterior(image)
                latents = mean + torch.randn_like(mean) * (0.5 * log_variance).exp()
                kl = 0.5 * (mean.square() + log_variance.exp() - log_variance - 1).mean()
                result = model.reconstruct(latents).float()
                pixel = (result - image).abs().mean()
                distance = perceptual(result, image).float().mean()
                critic.requires_grad_(False)
                generator = -critic(result).float().mean()
                critic.requires_grad_(True)
                total = (
                    pixel + PERCEPTUAL_WEIGHT * distance + KL_WEIGHT * kl + adversarial * generator
                )
                real, fake = critic(torch.cat((image, result.detach()))).float().chunk(2)
                hinge = 0.5 * (functional.relu(1 - real).mean() + functional.relu(1 + fake).mean())
            total.backward()
            hinge.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            optimizer.step()
            challenger.step()
            return torch.stack(
                (total, pixel, distance, kl, generator, hinge, norm, mean.square().mean().sqrt())
            ).detach()

        for _ in range(4):
            step()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            metrics = step()
        graph.replay()
        for training in (optimizer, challenger):
            for state in training.state.values():
                for tensor in state.values():
                    tensor.zero_()
        writer = None if smoke else SummaryWriter(str(directory / "tensorboard"))
        torch.cuda.synchronize()
        started = time.monotonic()
        elapsed = 0.0
        count = 0
        next_report = 0.0
        tags = ("loss", "l1", "lpips", "kl", "generator", "hinge", "norm", "rms")
        while elapsed < SECONDS:
            progress = elapsed / SECONDS if not smoke else count / 32
            decay = min(1.0, max(0.01, (1 - progress) / 0.5))
            warmup = min(1.0, (count + 8) / 400)
            rate.fill_(LEARNING_RATE * warmup * decay)
            critic_rate.fill_(0.000025 * decay if progress >= 0.1 else 0)
            adversarial.fill_(GAN_WEIGHT * min(1, max(0, (progress - 0.1) / 0.1)))
            for _ in range(8):
                batch.copy_(next(stream), non_blocking=True)
                graph.replay()
                count += 1
            torch.cuda.synchronize()
            elapsed = time.monotonic() - started
            if elapsed >= next_report or elapsed >= SECONDS or smoke:
                values = dict(zip(tags, metrics.tolist(), strict=True))
                if not all(map(math.isfinite, values.values())):
                    raise FloatingPointError(values)
                print(
                    count, round(elapsed, 2), round(count * BATCH / elapsed, 1), values, flush=True
                )
                if writer:
                    for key, value in values.items():
                        writer.add_scalar("train/" + key, value, count)
                next_report = elapsed + 30
            if smoke and count >= 32:
                break
        if writer:
            writer.close()
        summary = dict(
            seconds=elapsed,
            steps=count,
            samples=count * BATCH,
            peak_gb=torch.cuda.max_memory_allocated() / 1e9,
            final=values,
        )
        print(summary)
        (directory / "train.json").write_text(json.dumps(summary, indent=2))
        torch.save(model.state_dict(), directory / "checkpoints" / "model.pt")
