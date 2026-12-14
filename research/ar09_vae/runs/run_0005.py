"""Local pixel flow with a latent-conditioned clean image predictor."""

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

ENCODER = "window"
DECODER = "window"
SEED = 0
SECONDS = 1800
BATCH = 16
SIZE = 256
WIDTH = 192
LEARNING_RATE = 0.0003
KL_WEIGHT = 0.0001

STEPS = 8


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


class Pyramid(Autoencoder):
    def __init__(self) -> None:
        super().__init__()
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
            nn.Conv2d(WIDTH, 384, 3, padding=1),
            nn.PixelShuffle(2),
            Residual(96),
            nn.Conv2d(96, 192, 3, padding=1),
            nn.PixelShuffle(2),
            Residual(48),
            nn.Conv2d(48, 12, 3, padding=1),
            nn.PixelShuffle(2),
        )

        self.refine = nn.Sequential(
            nn.PixelUnshuffle(2),
            nn.Conv2d(28, 64, 3, padding=1),
            Residual(64),
            Residual(64),
            nn.Conv2d(64, 12, 3, padding=1),
            nn.PixelShuffle(2),
        )

    def denoise(self, base: torch.Tensor, noisy: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        """Base and noisy RGB [B,3,H,W] on [-1,1] scale, noise fraction [B,1,1,1] to clean RGB."""
        difference = (noisy.float() - (1 - sigma) * base.float()) / sigma.clamp_min(0.02)
        condition = torch.cat((base.float(), difference, sigma.expand_as(base[:, :1])), dim=1)
        return base.float() + 0.1 * self.refine(condition.to(base.dtype)).float()

    def single_forward(self, latents: torch.Tensor) -> torch.Tensor:
        """[B,32,1,h,w] to one denoised RGB [B,3,8h,8w] on the [0,1] scale."""
        base = self.decoder(latents[:, :, 0].bfloat16())
        noise = torch.randn_like(base, dtype=torch.float32)
        sigma = torch.ones((len(base), 1, 1, 1), device=base.device)
        return self.denoise(base, noise, sigma) * 0.5 + 0.5

    @property
    def sampler(self) -> str:
        return f"posterior mean, Euler {STEPS} steps, sigma=(1-t)^3"

    def posterior(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """RGB [B,3,H,W] in [-1,1] to mean and log variance [B,32,H/8,W/8]."""
        mean, offset = self.encoder(image).float().chunk(2, dim=1)
        return mean, (offset - 8).clamp(-18, 2)

    def reconstruct(self, latents: torch.Tensor) -> torch.Tensor:
        """[B,32,h,w] to unclamped RGB [B,3,8h,8w] on the [-1,1] scale."""
        base = self.decoder(latents)
        state = torch.randn_like(base, dtype=torch.float32)
        for index in range(STEPS):
            sigma = (1 - index / STEPS) ** 3
            following = (1 - (index + 1) / STEPS) ** 3
            level = torch.full((len(base), 1, 1, 1), sigma, device=base.device)
            clean = self.denoise(base, state, level)
            state = clean + (following / sigma) * (state - clean)
        return state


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
        print("parameters", sum(parameter.numel() for parameter in model.parameters()))
        rate = torch.zeros((), device="cuda")
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=rate,
            betas=(0.9, 0.99),
            weight_decay=0.01,
            capturable=True,
            fused=True,
        )
        torch.manual_seed(SEED + 3000)
        batch = next(stream).cuda()

        def step() -> torch.Tensor:
            """Return CUDA float32 scalars [total, L1, velocity MSE, KL, norm, latent RMS]."""
            optimizer.zero_grad(set_to_none=True)

            image = batch.permute(0, 3, 1, 2).float().div(127.5).sub(1)
            with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
                mean, log_variance = model.posterior(image)
                latents = mean + torch.randn_like(mean) * (0.5 * log_variance).exp()
                kl = 0.5 * (mean.square() + log_variance.exp() - log_variance - 1).mean()
                base = model.decoder(latents)
                sigma = torch.rand((len(image), 1, 1, 1), device="cuda").clamp_min(0.02)
                noisy = (1 - sigma) * image + sigma * torch.randn_like(image)
                prediction = model.denoise(base, noisy, sigma)
                velocity = ((prediction - image) / sigma).square().mean()
                pixel = (prediction - image).abs().mean()
                total = velocity + KL_WEIGHT * kl
            total.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            return torch.stack(
                (total, pixel, velocity, kl, norm, mean.square().mean().sqrt())
            ).detach()

        for _ in range(4):
            step()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            metrics = step()
        graph.replay()
        for training in (optimizer,):
            for state in training.state.values():
                for tensor in state.values():
                    tensor.zero_()
        writer = None if smoke else SummaryWriter(str(directory / "tensorboard"))
        torch.cuda.synchronize()
        started = time.monotonic()
        elapsed = 0.0
        count = 0
        next_report = 0.0
        tags = ("loss", "l1", "velocity", "kl", "norm", "rms")
        while elapsed < SECONDS:
            progress = elapsed / SECONDS if not smoke else count / 32
            decay = min(1.0, max(0.01, (1 - progress) / 0.5))
            warmup = min(1.0, (count + 8) / 400)
            rate.fill_(LEARNING_RATE * warmup * decay)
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
