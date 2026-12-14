"""Keep the training objective and add late decoder-only regularization of boundary noise."""

import json
import math
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from interface import Autoencoder, Crops, Experiment
from torch import nn
from torch.utils.data import DataLoader, get_worker_info
from torch.utils.tensorboard import SummaryWriter
from torchmetrics.functional.image.lpips import _LPIPS, _normalize_tensor

from stdev.paths import MODELS_DIRECTORY
from stdev.vaes.kvae_image_model import KVAEImage

PEAK_WEIGHT = 18.0
PEAK_START = 0.6
PEAK_END = 0.8
TEACHER_WEIGHT = 0.1
TEACHER_SCALE = 1.0
ENCODER = "window"
DECODER = "window"
SEED = 0
SECONDS = 1800
BATCH = 16
SIZE = 256
SUPERVISED = BATCH // 4
assert 0 < SUPERVISED <= BATCH
WIDTH = 384
LEARNING_RATE = 0.0003
KL_WEIGHT = 0.0001
PERCEPTUAL_WEIGHT = 0.25


EXCLUDED_ROWS = (24680, 26573, 28922, 33187, 34421, 42983, 49510)


class ScreenedCrops(Crops):
    """Preserve the original sampler stream and redraw only excluded photos."""

    def __iter__(self) -> Iterator[np.ndarray]:
        """Yield uint8 RGB [SIZE,SIZE,3] crops from the original 49,691-row cache."""
        worker = get_worker_info()
        identity = worker.id if worker else 0
        random = np.random.default_rng([self.seed, identity])
        redraw = np.random.default_rng([self.seed, identity, 91874])
        while True:
            index = random.integers(self.ends[-1])
            while index in EXCLUDED_ROWS:
                index = redraw.integers(self.ends[-1])
            shard = self.ends.searchsorted(index, side="right")
            row = index - (self.ends[shard - 1] if shard else 0)
            top, left = random.integers(1025 - self.size, size=2)
            yield self.shards[shard][row, top : top + self.size, left : left + self.size].copy()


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
            nn.Conv2d(12, 96, 3, padding=1),
            Residual(96),
            nn.Conv2d(96, 192, 4, stride=2, padding=1),
            Residual(192),
            nn.Conv2d(192, WIDTH, 4, stride=2, padding=1),
            trunk(ENCODER),
            nn.Conv2d(WIDTH, 64, 1),
        )
        torch.manual_seed(SEED + 1000)
        self.decoder = nn.Sequential(
            nn.Conv2d(32, WIDTH, 1),
            trunk(DECODER),
            nn.Conv2d(WIDTH, 768, 3, padding=1),
            nn.PixelShuffle(2),
            Residual(192),
            nn.Conv2d(192, 384, 3, padding=1),
            nn.PixelShuffle(2),
            Residual(96),
            nn.Conv2d(96, 12, 3, padding=1),
            nn.PixelShuffle(2),
        )

    def posterior(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """RGB [B,3,H,W] in [-1,1] to mean and log variance [B,32,H/8,W/8]."""
        mean, offset = self.encoder(image).float().chunk(2, dim=1)
        return mean, (offset - 8).clamp(-18, 2)

    def reconstruct(self, latents: torch.Tensor) -> torch.Tensor:
        """[B,32,h,w] to unclamped RGB [B,3,8h,8w] on the [-1,1] scale."""
        return self.decoder(latents)


def distance_vgg(perceptual: _LPIPS, result: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
    """Compare RGB tensors [B,3,H,W] on the [-1,1] scale and return a scalar."""
    predicted = perceptual.scaling_layer(result)
    target = perceptual.scaling_layer(image)
    distance = result.new_zeros((), dtype=torch.float32)
    for index in range(5):
        transform = getattr(perceptual.net, f"slice{index + 1}")
        predicted = transform(predicted)
        target = transform(target)
        source = _normalize_tensor(predicted)
        reference = _normalize_tensor(target)
        error = perceptual.lins[index]((source - reference).square()).float().mean()
        distance = distance + error
        if index < 3:
            generated = source.flatten(2)
            real = reference.flatten(2)
            count = real.shape[-1]
            difference = (
                (generated @ generated.transpose(1, 2)).float()
                - (real @ real.transpose(1, 2)).float()
            ) / count
            texture = (difference.square().sum((1, 2)) + 1e-10).sqrt().mean()
            distance = distance + 0.6 * texture
    return distance


def profile(delta: torch.Tensor, relative: bool = False) -> torch.Tensor:
    """Penalize above-average gradient RMS across phases on [4,3,256,256] perturbations in training units."""
    moments = []
    for field in (delta, delta.transpose(2, 3)):
        edges = field[:, :, 8:-8, 8:-8] - field[:, :, 8:-8, 7:-9]
        segments = edges.reshape(len(field), 3, 30, 8, 30, 8)
        moments.append(segments.square().mean((0, 1, 2, 3, 4)))
        moments.append(segments.mean(3).square().mean((0, 1, 2, 3)))
    strength = (torch.stack(moments) + 1e-10).sqrt()
    average = strength.mean(1, keepdim=True)
    target = average.detach()
    if relative:
        return (torch.relu(strength / average - 1).square() * target).mean()
    return (torch.relu(strength - target).square() / target).mean()


def peak_loss(
    model: Pyramid, mean: torch.Tensor, z: torch.Tensor, clean: torch.Tensor, noise: torch.Tensor
) -> torch.Tensor:
    """Compare RGB [-1,1] decodes [16,3,256,256] of posterior samples to perturbed decodes.
    Means and samples [16,32,32,32] use raw units. Noise [4,32,32,32] is standard Gaussian.
    The scalar result contributes only to the decoder.
    """
    scale = mean.detach().std((0, 2, 3), correction=0, keepdim=True)
    perturbed = z[:4].detach() + 0.15 * scale * noise
    alternative = model.reconstruct(perturbed).float()
    return profile(alternative - clean[:4], True)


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
                ScreenedCrops(SIZE, SEED, smoke_mode),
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
        perceptual = _LPIPS(net="vgg").requires_grad_(False).eval().to(**layout)
        print("parameters", sum(parameter.numel() for parameter in model.parameters()))
        alignment_rate = torch.full((), TEACHER_WEIGHT, device="cuda")
        rate = torch.zeros((), device="cuda")
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=rate,
            betas=(0.9, 0.99),
            weight_decay=0.01,
            capturable=True,
            fused=True,
        )
        teacher = KVAEImage.from_directory(MODELS_DIRECTORY / "KVAE-2D-3.0")
        del teacher.decoder
        teacher.to(
            device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last
        ).eval().requires_grad_(False)
        torch.manual_seed(SEED + 3000)
        batch = next(stream).cuda()

        generator = torch.Generator(device="cuda").manual_seed(SEED + 67121)
        auxiliary_draw = torch.empty(
            4, 32, 32, 32, device="cuda", memory_format=torch.channels_last
        )
        auxiliary_draw.normal_(generator=generator)
        auxiliary_weight = torch.full((), PEAK_WEIGHT, device="cuda")

        def step(regularize: bool = False) -> torch.Tensor:
            """Return CUDA float32 scalars [total, L1, LPIPS, KL, norm, latent RMS, alignment, peaks, weight]."""
            optimizer.zero_grad(set_to_none=True)
            image = batch.permute(0, 3, 1, 2).float().div(127.5).sub(1)
            with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
                mean, log_variance = model.posterior(image)
                latents = mean + torch.randn_like(mean) * (0.5 * log_variance).exp()
                kl = 0.5 * (mean.square() + log_variance.exp() - log_variance - 1).mean()
                result = model.reconstruct(latents).float()
                pixel = (result - image).abs().mean()
                distance = distance_vgg(perceptual, result, image)
                total = pixel + PERCEPTUAL_WEIGHT * distance + KL_WEIGHT * kl
                with torch.no_grad():
                    examples = image[:SUPERVISED].bfloat16()
                    anchor = teacher.encode(examples).float()
                alignment = (mean[:SUPERVISED] - TEACHER_SCALE * anchor).square().mean()
                total = total + alignment_rate * alignment
                peaks = (
                    peak_loss(model, mean, latents, result, auxiliary_draw)
                    if regularize
                    else total.new_zeros(())
                )
            if regularize:
                (auxiliary_weight * peaks).backward(
                    inputs=tuple(model.decoder.parameters()), retain_graph=True
                )
            total.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            return torch.stack(
                (
                    total,
                    pixel,
                    distance,
                    kl,
                    norm,
                    mean.square().mean().sqrt(),
                    alignment,
                    peaks,
                    auxiliary_weight,
                )
            ).detach()

        for _ in range(4):
            step()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            metrics = step()
        graph.replay()
        ordinary_draw_state = torch.cuda.get_rng_state()
        for _ in range(4):
            step(True)
        late_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(late_graph, stream=torch.cuda.current_stream()):
            late_metrics = step(True)
        late_graph.replay()
        torch.cuda.synchronize()
        torch.cuda.set_rng_state(ordinary_draw_state)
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
        tags = ("loss", "l1", "lpips", "kl", "norm", "rms", "alignment", "peaks", "peak_weight")
        while elapsed < SECONDS:
            progress = elapsed / SECONDS if not smoke else count / 32
            decay = min(1.0, max(0.01, (1 - progress) / 0.5))
            warmup = min(1.0, (count + 8) / 400)
            fraction = max(0.0, min(1.0, (progress - 0.4) / (0.8 - 0.4)))
            alignment_rate.fill_(TEACHER_WEIGHT + fraction * (0.02 - TEACHER_WEIGHT))
            rate.fill_(LEARNING_RATE * warmup * decay)
            fraction = max(0.0, min(1.0, (progress - PEAK_START) / (PEAK_END - PEAK_START)))
            auxiliary_weight.fill_(PEAK_WEIGHT * fraction)
            late = fraction > 0
            active = late_graph if late else graph
            for _ in range(8):
                batch.copy_(next(stream), non_blocking=True)
                if late:
                    auxiliary_draw.normal_(generator=generator)
                active.replay()
                count += 1
            torch.cuda.synchronize()
            elapsed = time.monotonic() - started
            if elapsed >= next_report or elapsed >= SECONDS or smoke:
                values = dict(zip(tags, (late_metrics if late else metrics).tolist(), strict=True))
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
