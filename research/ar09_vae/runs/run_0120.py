"""Train a local WiT with learnable filters initialized from a color pyramid."""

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


def mix(width: int, channels: int, generator: torch.Generator) -> torch.Tensor:
    """Return orthonormal fp32 channel directions [width,channels] on the CPU."""
    return torch.linalg.qr(torch.randn(width, channels, generator=generator)).Q.contiguous()


@torch.no_grad()
def project(layer: nn.Module, output: torch.Tensor, mapping: torch.Tensor | None = None) -> None:
    """Set output.T @ weight to mapping in a trainable layer.

    output contains orthonormal columns [out,signals]. The optional fp32 map
    [signals,in,k,k] maps features to signals in that basis. With no map,
    the selected residual directions start at zero. Other directions retain
    their original random projections.
    """
    matrix = layer.weight.flatten(1)
    delta = -(output.T @ matrix)
    if mapping is not None:
        delta.add_(mapping.flatten(1))
    matrix.addmm_(output, delta)
    layer.bias.sub_(output @ (output.T @ layer.bias))


def synthesis(sharp: bool) -> torch.Tensor:
    """Return separable fp32 filters [4,3,3] for the four phases of a factor-two upsample."""
    left = torch.tensor([5, 30, -3]) / 32 if sharp else torch.tensor([0.25, 0.75, 0.0])
    taps = torch.stack((left, left.flip(0)))
    return torch.einsum("pi,qj->pqij", taps, taps).reshape(4, 3, 3)


def map_signals(
    layer: nn.Conv2d, source: torch.Tensor, target: torch.Tensor, filters: torch.Tensor, gain: float
) -> None:
    """Install [out_signals,in_signals,k,k] maps between two fp32 orthonormal channel bases.

    source is [inputs,in_signals]. target is [outputs,out_signals]. Kernels
    keep the layer's original stride and padding.
    """
    project(layer, target, torch.einsum("oiyx,ci->ocyx", filters, source) * gain)


def preserve(block: nn.Module, directions: torch.Tensor) -> None:
    """Remove only the residual contributions along [width,signals] orthonormal columns."""
    if isinstance(block, nn.Sequential):
        for layer in block:
            project(layer.project, directions)
            project(layer.reduce, directions)
    else:
        project(block.branch[-1], directions)


def encode_initial(
    encoder: nn.Sequential, latent: torch.Tensor, generator: torch.Generator
) -> None:
    """Set means in [32,24] directions to 16 half-resolution luma and eight quarter-resolution chroma samples."""
    early = mix(encoder[1].out_channels, 3, generator)
    middle = mix(encoder[3].out_channels, 6, generator)
    deep = mix(encoder[5].out_channels, 24, generator)
    opponent = torch.tensor([[0.25, 0.5, 0.25], [0.5, 0, -0.5], [-0.25, 0.5, -0.25]])
    first = torch.zeros(3, 12, 3, 3)
    first[:, :, 1, 1] = opponent.repeat_interleave(4, 1) / 4
    map_signals(encoder[1], torch.eye(12), early, first, 4.0)
    preserve(encoder[2], early)
    reduce = torch.zeros(6, 3, 4, 4)
    reduce[:4, 0, 1:3, 1:3] = torch.eye(4).view(4, 2, 2)
    reduce[4, 1, 1:3, 1:3] = 0.25
    reduce[5, 2, 1:3, 1:3] = 0.25
    map_signals(encoder[3], early, middle, reduce, 1.0)
    preserve(encoder[4], middle)
    pack = torch.zeros(24, 6, 4, 4)
    pack[:, :, 1:3, 1:3] = torch.eye(24).view(24, 6, 2, 2)
    map_signals(encoder[5], middle, deep, pack, 1.0)
    preserve(encoder[6], deep)
    means = torch.cat((latent, torch.zeros_like(latent)), dim=0)
    map_signals(encoder[7], deep, means, torch.eye(24).view(24, 24, 1, 1), 0.5)


def decode_initial(
    decoder: nn.Sequential, latent: torch.Tensor, generator: torch.Generator, sharp: bool
) -> None:
    """Map [32,24] latent directions back to RGB with overlapping upsampling filters."""
    deep = mix(decoder[0].out_channels, 24, generator)
    middle = mix(decoder[2].out_channels // 4, 6, generator)
    early = mix(decoder[5].out_channels // 4, 3, generator)
    map_signals(decoder[0], latent, deep, torch.eye(24).view(24, 24, 1, 1), 2.0)
    preserve(decoder[1], deep)
    unpack = torch.zeros(24, 24, 3, 3)
    unpack[:, :, 1, 1] = torch.eye(24)
    map_signals(decoder[2], deep, torch.kron(middle, torch.eye(4)), unpack, 1.0)
    preserve(decoder[4], middle)
    up = synthesis(sharp)
    expand = torch.zeros(12, 6, 3, 3)
    expand[:4, :4, 1, 1] = torch.eye(4)
    expand[4:8, 4] = up
    expand[8:, 5] = up
    map_signals(decoder[5], middle, torch.kron(early, torch.eye(4)), expand, 1.0)
    preserve(decoder[7], early)
    color = torch.tensor([[1.0, 1.0, -1.0], [1.0, 0.0, 1.0], [1.0, -1.0, -1.0]])
    filters = torch.einsum("oi,pyx->opiyx", color, up).reshape(12, 3, 3, 3)
    map_signals(decoder[8], early, torch.eye(12), filters, 0.25)


def initialize_pyramid(model: nn.Module, mode: str, seed: int, sharp: bool) -> None:
    """Set a matched signal path at initialization. All parameters remain trainable."""
    assert mode in ("encoder", "decoder", "both")
    latent = mix(32, 24, torch.Generator().manual_seed(seed + 4010))
    if mode in ("encoder", "both"):
        encode_initial(model.encoder, latent, torch.Generator().manual_seed(seed + 4011))
    if mode in ("decoder", "both"):
        decode_initial(model.decoder, latent, torch.Generator().manual_seed(seed + 4012), sharp)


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
        model = self.build()
        initialize_pyramid(model, "both", SEED, False)
        model.to(**layout)
        perceptual = _LPIPS(net="vgg").requires_grad_(False).eval().to(**layout)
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
            """Return CUDA float32 scalars [total, L1, LPIPS, KL, norm, latent RMS]."""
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
            total.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            return torch.stack(
                (total, pixel, distance, kl, norm, mean.square().mean().sqrt())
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
        tags = ("loss", "l1", "lpips", "kl", "norm", "rms")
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
