"""Train only a new local WiT decoder on full-image frozen 0133 codes.

Encoder blocks from stdev.vaes.kvae_image_model (Kandinsky Lab KVAE, MIT,
Copyright Kandinsky Lab). Decoder uses AR09 run 0134's Steppe-style blocks.
"""

import hashlib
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

from stdev.paths import TRAINING_DATA_DIRECTORY, research_run_directory

FROZEN_ENCODER = "0133"
WIDTH = 512
DEPTH = 9
MIDDLE_WIDTH = 224
FINE_WIDTH = MIDDLE_WIDTH // 2
SEED = 0
SECONDS = 1800
BATCH = 16
SIZE = 256
LEARNING_RATE = 0.0003
KL_WEIGHT = 0.0001
PERCEPTUAL_WEIGHT = 0.25
CACHE = TRAINING_DATA_DIRECTORY / "ar09_frozen_8192" / FROZEN_ENCODER
ENCODER_SOURCE = research_run_directory("ar09_vae", "run_0133") / "checkpoints" / "model.pt"


class PosteriorCrops(Crops):
    """Match crops on the original RGB grid to full-image posteriors at stride eight."""

    def __init__(self, smoke: bool) -> None:
        super().__init__(SIZE, SEED, smoke)
        metadata = json.loads((CACHE / "manifest.json").read_text())
        identity = metadata["identity"]
        self.count = identity["count"]
        self.rows = identity["shard"]
        assert self.count == 8192 and self.rows == 256 and self.count < 24680
        with ENCODER_SOURCE.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == identity[FROZEN_ENCODER]
        with (TRAINING_DATA_DIRECTORY / "rgb_4klsdb_49k" / "manifest.json").open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == identity["source"]
        self.maps = []
        for i, record in enumerate(metadata["parts"]):
            assert record["identity"] == identity and record["start"] == i * self.rows
            array = np.load(CACHE / f"{i:03d}.npy", mmap_mode="r")
            assert array.shape == (self.rows, 128, 128, 64) and array.dtype == np.float16
            self.maps.append(array)
        assert len(self.maps) * self.rows == self.count

    def __iter__(self) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield paired RGB [256,256,3] bytes and [32,32,64] raw mean and log variance."""
        worker = get_worker_info()
        random = np.random.default_rng([self.seed, worker.id if worker else 0])
        while True:
            index = int(random.integers(self.count))
            shard = int(self.ends.searchsorted(index, side="right"))
            row = index - (self.ends[shard - 1] if shard else 0)
            top, left = random.integers(0, (1024 - SIZE) // 64 + 1, size=2) * 64
            pixels = self.shards[shard][row, top : top + SIZE, left : left + SIZE].copy()
            code = self.maps[index // self.rows][
                index % self.rows, top // 8 : (top + SIZE) // 8, left // 8 : (left + SIZE) // 8
            ].copy()
            yield pixels, code


WINDOW = 8


class ChannelAffine(nn.Module):
    """Fixed local affine layer of the frozen 0133 encoder."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.bias = nn.Parameter(torch.zeros(width))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Pointwise affine map of [B,C,H,W] features."""
        return torch.addcmul(
            self.bias.to(features.dtype)[None, :, None, None],
            self.weight.to(features.dtype)[None, :, None, None],
            features,
        )


class ResnetBlock2D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.nonlinearity = nn.SiLU()
        self.norm1 = ChannelAffine(in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm2 = ChannelAffine(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.nin_shortcut = (
            nn.Conv2d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """[B,C,H,W] to [B,D,H,W] teacher features."""
        hidden = self.conv1(self.nonlinearity(self.norm1(features)))
        hidden = self.conv2(self.nonlinearity(self.norm2(hidden)))
        return self.nin_shortcut(features) + hidden


class SpatialSelfAttention2D(nn.Module):
    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.norm = ChannelAffine(in_channels)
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
    def __init__(self, channels: int, num_res_blocks: int) -> None:
        super().__init__()
        assert num_res_blocks == 2
        self.block_1 = ResnetBlock2D(channels, channels)
        self.attn_1 = SpatialSelfAttention2D(channels)
        self.block_2 = ResnetBlock2D(channels, channels)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """[B,C,h,w] to the same shape using 8×8 teacher attention."""
        return self.block_2(self.attn_1(self.block_1(features)))


class PXSDownsample(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.spatial_conv = nn.Conv2d(
            channels, channels, kernel_size=3, stride=2, padding=1, padding_mode="zeros"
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
        self.norm_out = ChannelAffine(block_out)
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


def load_encoder() -> Encoder2D:
    """Use only the trained local encoder of 0133 as a frozen encoder."""
    path = research_run_directory("ar09_vae", "run_0133") / "checkpoints" / "model.pt"
    with path.open("rb") as stream:
        assert (
            hashlib.file_digest(stream, "sha256").hexdigest()
            == "385f2e47bee090ec9f808ac88976d12107d02836f911b454bcb8997b55d856b3"
        )
    original = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    state = {
        name.removeprefix("encoder."): tensor
        for name, tensor in original.items()
        if name.startswith("encoder.")
    }
    model = Encoder2D(128, (1, 2, 4, 4), 2, 32, 2)
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False)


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


def trunk() -> nn.Module:
    return nn.Sequential(*(Window(WIDTH, 4 * (index % 2)) for index in range(DEPTH)))


class FrozenPair(Autoencoder):
    """Freeze the 0133 encoder, keeping the original external latent coordinates."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = Encoder2D(128, (1, 2, 4, 4), 2, 32, 2).eval().requires_grad_(False)

        torch.manual_seed(SEED + 1000)
        self.decoder = nn.Sequential(
            nn.Conv2d(32, WIDTH, 1),
            trunk(),
            nn.Conv2d(WIDTH, MIDDLE_WIDTH * 4, 3, padding=1),
            nn.PixelShuffle(2),
            Residual(MIDDLE_WIDTH),
            nn.Conv2d(MIDDLE_WIDTH, FINE_WIDTH * 4, 3, padding=1),
            nn.PixelShuffle(2),
            Residual(FINE_WIDTH),
            nn.Conv2d(FINE_WIDTH, 12, 3, padding=1),
            nn.PixelShuffle(2),
        )

    def posterior(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """RGB [B,3,H,W] in [-1,1] to raw means and log variances [B,32,H/8,W/8]."""
        mean, logvar = self.encoder(image).float().chunk(2, dim=1)
        return mean, logvar.clamp(-18, 2)

    def reconstruct(self, latents: torch.Tensor) -> torch.Tensor:
        """Raw [B,32,h,w] means to unclamped RGB [B,3,8h,8w] on the [-1,1] scale."""
        return self.decoder(latents)

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        """RGB [B,3,H,W] in [0,1] to original wrapper posterior means [B,32,1,H/8,W/8]."""
        means = self.posterior(pixels.mul(2).sub(1).to(self.encoder.conv_in.weight.dtype))[
            0
        ].unsqueeze(2)
        return means

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Wrapper codes [B,32,1,h,w] to unclamped RGB [B,3,8h,8w] on the [0,1] scale."""
        codes = latents
        return (
            self.reconstruct(codes.squeeze(2).to(self.decoder[0].weight.dtype))
            .float()
            .add(1)
            .mul(0.5)
        )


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


def signature(module: nn.Module) -> str:
    """Hash parameters independent of tensor strides and device."""
    digest = hashlib.sha256()
    for item in module.parameters():
        digest.update(item.detach().cpu().contiguous().numpy())
    return digest.hexdigest()


class Run(Experiment):
    def get_name(self) -> str:
        return Path(__file__).stem

    def build(self) -> FrozenPair:
        return FrozenPair()

    def load(self, smoke: bool) -> FrozenPair:
        model = self.build()
        state = torch.load(
            self.directory(smoke) / "checkpoints" / "model.pt",
            weights_only=True,
            map_location="cpu",
            mmap=True,
        )
        model.load_state_dict(state, strict=True)
        model.encoder.to(device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last)
        model.decoder.to(device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last)
        return model.cuda().eval()

    def train(self, smoke_mode: bool = False) -> None:
        torch.manual_seed(SEED)
        directory = self.directory(smoke_mode)
        (directory / "checkpoints").mkdir(exist_ok=True, parents=True)
        stream = iter(
            DataLoader(
                PosteriorCrops(smoke_mode),
                batch_size=BATCH,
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
        """Decode paired [16,32,32,64] posteriors against [16,256,256,3] RGB bytes."""
        model = self.build()
        model.encoder = load_encoder()
        frozen = signature(model.encoder)
        initial = signature(model.decoder)
        layout = {"device": "cuda", "memory_format": torch.channels_last}
        model.decoder.to(**layout)
        assert not any(parameter.requires_grad for parameter in model.encoder.parameters())
        parameters = sum(p.numel() for p in model.decoder.parameters())
        print(
            "encoder",
            FROZEN_ENCODER,
            frozen,
            "initial decoder",
            initial,
            "parameters",
            parameters,
            flush=True,
        )
        perceptual = _LPIPS(net="vgg").eval().requires_grad_(False).to(**layout)
        rate = torch.zeros((), device="cuda")
        optimizer = torch.optim.AdamW(
            model.decoder.parameters(),
            lr=rate,
            betas=(0.9, 0.99),
            weight_decay=0.01,
            capturable=True,
            fused=True,
        )
        first = next(stream)
        pixels, posterior = (item.cuda() for item in first)
        fingerprint = [hashlib.sha256(item.numpy()).hexdigest() for item in first]

        def step() -> torch.Tensor:
            """Return CUDA loss, RGB L1, VGG plus Gram, constant KL, gradient norm and raw mean RMS."""
            optimizer.zero_grad(set_to_none=True)
            image = pixels.permute(0, 3, 1, 2).float().div(127.5).sub(1)
            mean, logvar = posterior.permute(0, 3, 1, 2).float().chunk(2, dim=1)
            kl = 0.5 * (mean.square() + logvar.exp() - logvar - 1).mean()
            with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
                result = model.reconstruct(
                    mean.contiguous(memory_format=torch.channels_last)
                ).float()
                pixel = (result - image).abs().mean()
                distance = distance_vgg(perceptual, result, image)
                total = pixel + PERCEPTUAL_WEIGHT * distance + KL_WEIGHT * kl
            total.backward()
            norm = nn.utils.clip_grad_norm_(model.decoder.parameters(), 1.0)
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
        assert signature(model.decoder) == initial
        for state in optimizer.state.values():
            for value in state.values():
                value.zero_()
        assert all(p.grad is not None for p in model.decoder.parameters())
        writer = None if smoke else SummaryWriter(str(directory / "tensorboard"))
        torch.cuda.synchronize()
        started = time.monotonic()
        elapsed = 0.0
        count = 0
        next_report = 0.0
        tags = ("loss", "l1", "lpips", "kl", "norm", "rms")
        snapshots = []
        next_snapshot = 600
        while elapsed < SECONDS:
            progress = elapsed / SECONDS if not smoke else count / 32
            decay = min(1.0, max(0.01, (1 - progress) / 0.5))
            rate.fill_(LEARNING_RATE * min(1.0, (count + 8) / 400) * decay)
            for _ in range(8):
                picture, target = next(stream)
                pixels.copy_(picture, non_blocking=True)
                posterior.copy_(target, non_blocking=True)
                graph.replay()
                count += 1
            torch.cuda.synchronize()
            elapsed = time.monotonic() - started
            if not smoke and elapsed >= next_snapshot and next_snapshot < SECONDS:
                minute = next_snapshot // 60
                path = directory / "checkpoints" / f"decoder_{minute:02d}.pt"
                torch.save(model.decoder.state_dict(), path)
                completed = time.monotonic() - started
                snapshots.append(
                    dict(minute=minute, seconds=elapsed, steps=count, save_time=completed - elapsed)
                )
                next_snapshot += 600
                elapsed = completed
            if elapsed >= next_report or elapsed >= SECONDS or smoke:
                values = dict(zip(tags, metrics.tolist(), strict=True))
                assert all(map(math.isfinite, values.values()))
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
        assert signature(model.encoder) == frozen
        assert signature(model.decoder) != initial
        summary = dict(
            seconds=elapsed,
            steps=count,
            samples=count * BATCH,
            peak_gb=torch.cuda.max_memory_allocated() / 1e9,
            snapshots=snapshots,
            final=values,
            encoder=FROZEN_ENCODER,
            encoder_sha256=frozen,
            decoder_initial=initial,
            decoder_parameters=parameters,
            first_batch=fingerprint,
        )
        print(summary)
        (directory / "train.json").write_text(json.dumps(summary, indent=2))
        torch.save(model.state_dict(), directory / "checkpoints" / "model.pt")
