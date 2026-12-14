"""Continue local 0133 + WiT 0141 with clean teacher responses. Gradual release = False.

Encoder blocks from stdev.vaes.kvae_image_model (Kandinsky Lab KVAE, MIT,
Copyright Kandinsky Lab). Decoder uses AR09 run 0134's Steppe-style blocks.
"""

import hashlib
import json
import math
import os
import time
from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as distributed
import torch.nn.functional as functional
from interface import Autoencoder, Crops, Experiment
from torch import nn
from torch.utils.data import DataLoader, get_worker_info
from torch.utils.tensorboard import SummaryWriter
from torchmetrics.functional.image.lpips import _LPIPS, _normalize_tensor

from stdev.paths import TRAINING_DATA_DIRECTORY, research_run_directory

WIDTH = 384
DEPTH = 4
MIDDLE_WIDTH = 192
FINE_WIDTH = MIDDLE_WIDTH // 2
SEED = 144037
SECONDS = 3600
BATCH = 16
LIVE = 8
REAL = 12
SIZE = 256
RATES = (1e-4, 5e-6, 1e-6)
KL_WEIGHT = 1e-4
PERCEPTUAL_WEIGHT = 0.25
ANCHOR_WEIGHT = 0.02
GRAM_WEIGHT = 1.2
CACHE = TRAINING_DATA_DIRECTORY / "ar09_responses_0133"
ORIGINAL = TRAINING_DATA_DIRECTORY / "ar09_steppe_20k" / "0133"
PARENT = research_run_directory("ar09_vae", "run_0141") / "checkpoints" / "model.pt"
DIGEST = "cf3e450ccaef4e21888c088e0e7c911171581d19e692086465bb05a3807ed7c7"
MODE = "clean"
RELEASE = False


class ResponseBatches(Crops):
    """Align primary photos and teaching targets with crops of full-size codes."""

    def __init__(self, smoke: bool) -> None:
        super().__init__(SIZE, SEED, smoke)
        manifest = json.loads((CACHE / "manifest.json").read_text())
        stats = json.loads((ORIGINAL / "statistics.json").read_text())
        source = manifest["source"]
        assert (
            source["vae"]
            == stats["identity"]["weights"]
            == "385f2e47bee090ec9f808ac88976d12107d02836f911b454bcb8997b55d856b3"
        )
        assert (
            source["steppe"] == "cd9a51ee94697b0501925517c83ffeea23be3c0826df2902dcf696dbefe2ab05"
        )
        assert source["training_pixels"] == stats["training_pixels"] and source["steps"] == 4
        with (TRAINING_DATA_DIRECTORY / "rgb_4klsdb_49k" / "manifest.json").open("rb") as stream:
            assert (
                hashlib.file_digest(stream, "sha256").hexdigest()
                == "35641e402f73d5161a09999dd32a57e38b0f4fd3f20422a5a7c9f020b4bd6030"
            )
        self.codes = np.load(ORIGINAL / "1024.npy", mmap_mode="r")
        assert self.codes.shape == (20000, 32, 128, 128) and self.codes.dtype == np.float16
        excluded = np.linspace(8192, 49690, 24).round().astype(int)
        self.photos = np.setdiff1d(np.arange(len(self.codes)), excluded)
        self.indices = source["indices"]
        assert len(set(self.indices)) == source["rows"] == 4096
        assert set(self.indices).issubset(self.photos) and source["shard"] == 32
        self.renderings = []
        self.altered = []
        for shard, record in enumerate(manifest["shards"]):
            assert record["index"] == shard
            directory = CACHE / f"{shard:03d}"
            rgb = np.load(directory / (MODE + "_rgb.npy"), mmap_mode="r")
            assert rgb.shape == (32, 1024, 1024, 3) and rgb.dtype == np.uint8
            self.renderings.append(rgb)
            if MODE != "clean":
                code = np.load(directory / (MODE + "_z.npy"), mmap_mode="r")
                assert code.shape == (32, 128, 128, 32) and code.dtype == np.float16
                self.altered.append(code)
        assert len(self.renderings) * 32 == len(self.indices)

    def __iter__(self) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield paired RGB bytes [16,256,256,3] and raw FP16 codes [16,32,32,32] channels last."""
        worker = get_worker_info()
        random = np.random.default_rng([self.seed, worker.id if worker else 0])
        while True:
            pixels = np.empty((BATCH, SIZE, SIZE, 3), np.uint8)
            codes = np.empty((BATCH, SIZE // 8, SIZE // 8, 32), np.float16)
            photos = random.choice(self.photos, size=REAL)
            auxiliaries = random.integers(len(self.indices), size=BATCH - REAL)
            locations = random.integers(0, (1024 - SIZE) // 64 + 1, size=(BATCH, 2)) * 64
            for i, (top, left) in enumerate(locations):
                if i < REAL:
                    index = photos[i]
                    shard = self.ends.searchsorted(index, side="right")
                    row = index - (self.ends[shard - 1] if shard else 0)
                    photo = self.shards[shard][row]
                else:
                    position = auxiliaries[i - REAL]
                    index = self.indices[position]
                    shard, row = divmod(position, 32)
                    photo = self.renderings[shard][row]
                pixels[i] = photo[top : top + SIZE, left : left + SIZE]
                y, x = top // 8, left // 8
                if i < REAL or MODE == "clean":
                    codes[i] = self.codes[index, :, y : y + SIZE // 8, x : x + SIZE // 8].transpose(
                        1, 2, 0
                    )
                else:
                    codes[i] = self.altered[shard][row, y : y + SIZE // 8, x : x + SIZE // 8]
            yield pixels, codes


WINDOW = 8


class ChannelAffine(nn.Module):
    """Local affine layer initialized from the 0133 encoder."""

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


class LocalPair(Autoencoder):
    """Start with the exact local 0133 encoder and 0141 decoder."""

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
            distance = distance + GRAM_WEIGHT * texture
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

    def build(self) -> LocalPair:
        return LocalPair()

    def load(self, smoke: bool) -> LocalPair:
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
                ResponseBatches(smoke_mode),
                batch_size=None,
                num_workers=4,
                pin_memory=True,
                multiprocessing_context="fork",
                prefetch_factor=3,
            )
        )
        clock = os.environ.get("AR09_TIME_GROUP")
        if clock:
            suffix = ".smoke" if smoke_mode else ".full"
            distributed.init_process_group(
                "gloo",
                init_method=Path(clock + suffix).resolve().as_uri(),
                world_size=4,
                rank=int(self.get_name()[-4:]) - 144,
                timeout=timedelta(minutes=4),
            )
        try:
            with torch.cuda.stream(torch.cuda.Stream()):
                self.fit(stream, directory, smoke_mode)
        finally:
            if clock:
                distributed.destroy_process_group()

    def fit(
        self, stream: Iterator[tuple[torch.Tensor, torch.Tensor]], directory: Path, smoke: bool
    ) -> None:
        """Fit on RGB bytes [16,256,256,3] and paired raw FP16 codes [16,32,32,32] channels last."""
        with PARENT.open("rb") as file:
            assert hashlib.file_digest(file, "sha256").hexdigest() == DIGEST
        model = self.build()
        model.load_state_dict(
            torch.load(PARENT, weights_only=True, map_location="cpu", mmap=True), strict=True
        )
        initial = [signature(model.encoder), signature(model.decoder)]
        layout = {"device": "cuda", "memory_format": torch.channels_last}
        model.to(**layout)
        encoder = model.encoder
        late = [
            *encoder.mid.parameters(),
            *encoder.norm_out.parameters(),
            *encoder.conv_out.parameters(),
        ]
        early = [*encoder.conv_in.parameters(), *encoder.down.parameters()]
        groups = [list(model.decoder.parameters()), late, early]
        assert set(model.parameters()) == set(groups[0] + late + early)
        sizes = [sum(p.numel() for p in group) for group in groups]
        print(
            "parent",
            initial,
            "parameters",
            sizes,
            "auxiliary",
            MODE,
            "gradual",
            RELEASE,
            flush=True,
        )
        perceptual = _LPIPS(net="vgg").eval().requires_grad_(False).to(**layout)
        rates = [torch.zeros((), device="cuda") for _ in groups]
        optimizer = torch.optim.AdamW(
            [dict(params=group, lr=rate) for group, rate in zip(groups, rates, strict=True)],
            betas=(0.9, 0.99),
            weight_decay=0.01,
            capturable=True,
            fused=True,
        )
        first = next(stream)
        pixels, codes = (item.cuda() for item in first)
        fingerprint = [hashlib.sha256(item[:REAL].numpy()).hexdigest() for item in first]
        auxiliary = [hashlib.sha256(item[REAL:].numpy()).hexdigest() for item in first]
        stats = json.loads((ORIGINAL / "statistics.json").read_text())
        spread = torch.tensor(stats["std"], device="cuda").view(1, 32, 1, 1)

        def activate(stage: int) -> None:
            for index, group in enumerate(groups):
                for parameter in group:
                    parameter.requires_grad_(index <= stage)

        def step(stage: int) -> torch.Tensor:
            """Return seven scalar losses and gradient metrics in one detached CUDA vector."""
            optimizer.zero_grad(set_to_none=True)
            image = pixels.permute(0, 3, 1, 2).float().div(127.5).sub(1)
            cached = codes.permute(0, 3, 1, 2).float()
            with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
                mean, logvar = model.posterior(image[:LIVE])
                kl = 0.5 * (mean.square() + logvar.exp() - logvar - 1).mean()
                anchor = ((mean - cached[:LIVE]) / spread)[:, :, 8:-8, 8:-8].square().mean()
                inputs = torch.cat((mean, cached[LIVE:]), dim=0).contiguous(
                    memory_format=torch.channels_last
                )
                result = model.reconstruct(inputs).float()
                pixel = (result - image).abs().mean()
                distance = distance_vgg(perceptual, result, image)
                total = (
                    pixel + PERCEPTUAL_WEIGHT * distance + KL_WEIGHT * kl + ANCHOR_WEIGHT * anchor
                )
            total.backward()
            decoder_norm = nn.utils.clip_grad_norm_(groups[0], 1.0)
            encoder_norm = (
                nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
                if stage
                else pixel.new_zeros(())
            )
            optimizer.step()
            return torch.stack(
                (total, pixel, distance, kl, anchor.sqrt(), decoder_norm, encoder_norm)
            ).detach()

        final_stage = 2 if RELEASE else 0
        activate(final_stage)
        for _ in range(3):
            step(final_stage)
        graphs = []
        for stage in range(final_stage + 1):
            activate(stage)
            for _ in range(2):
                step(stage)
            assert all(
                (p.grad is not None) == (i <= stage)
                for i, group in enumerate(groups)
                for p in group
            )
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                metrics = step(stage)
            graph.replay()
            assert torch.isfinite(metrics).all()
            graphs.append((graph, metrics))
        assert [signature(model.encoder), signature(model.decoder)] == initial
        for state in optimizer.state.values():
            for value in state.values():
                value.zero_()
        writer = None if smoke else SummaryWriter(str(directory / "tensorboard"))
        torch.cuda.synchronize()
        sync = distributed.is_initialized()
        if sync:
            distributed.barrier()
        started = time.monotonic()
        elapsed = 0.0
        count = 0
        next_report = 0.0
        tags = ("loss", "l1", "perceptual", "kl", "drift", "decoder_norm", "encoder_norm")
        snapshots = []
        current = 0
        ticks = torch.zeros((), dtype=torch.float64, device="cpu")
        while elapsed < SECONDS:
            progress = count / 48 if smoke else elapsed / SECONDS
            section = min(2, int(progress * 3))
            if section > current:
                minute = section * 20
                if not smoke:
                    target = directory / "checkpoints" / f"minute_{minute:02d}.pt"
                    torch.save(model.state_dict(), target.with_suffix(".tmp"))
                    target.with_suffix(".tmp").replace(target)
                if smoke:
                    now = [signature(model.encoder), signature(model.decoder)]
                    assert (now[0] == initial[0]) == (section == 1 or not RELEASE)
                    assert now[1] != initial[1]
                snapshots.append(dict(minute=minute, seconds=elapsed, steps=count))
                current = section
            stage = min(section, final_stage)
            graph, metrics = graphs[stage]
            decay = min(1.0, max(0.01, (1 - progress) / 0.45))
            for index, rate in enumerate(rates):
                warmup = (
                    min(1.0, (count + 8) / 400)
                    if index == 0
                    else min(1.0, max(0.0, (progress - index / 3) * 60))
                )
                rate.fill_(RATES[index] * warmup * decay if index <= stage else 0.0)
            for _ in range(8):
                picture, target = next(stream)
                pixels.copy_(picture, non_blocking=True)
                codes.copy_(target, non_blocking=True)
                graph.replay()
                count += 1
            torch.cuda.synchronize()
            ticks.fill_(time.monotonic() - started)
            if sync:
                distributed.all_reduce(ticks, op=distributed.ReduceOp.MAX)
            elapsed = ticks.item()
            if elapsed >= next_report or elapsed >= SECONDS or smoke:
                values = dict(zip(tags, metrics.tolist(), strict=True))
                assert all(map(math.isfinite, values.values()))
                print(
                    count,
                    round(elapsed, 2),
                    round(count * BATCH / elapsed, 1),
                    stage,
                    values,
                    flush=True,
                )
                if writer:
                    for key, value in values.items():
                        writer.add_scalar("train/" + key, value, count)
                next_report = elapsed + 30
            if smoke and count >= 48:
                break
        if writer:
            writer.close()
        final = [signature(model.encoder), signature(model.decoder)]
        assert (final[0] != initial[0]) == RELEASE
        assert final[1] != initial[1]
        summary = dict(
            seconds=elapsed,
            steps=count,
            samples=count * BATCH,
            peak_gb=torch.cuda.max_memory_allocated() / 1e9,
            snapshots=snapshots,
            final=values,
            parent="0141",
            parent_weights=DIGEST,
            initial_encoder=initial[0],
            initial_decoder=initial[1],
            final_encoder=final[0],
            final_decoder=final[1],
            parameters=sizes,
            first_batch=fingerprint,
            first_auxiliary=auxiliary,
            synchronized=sync,
            unfreeze=RELEASE,
            auxiliary=MODE,
            learning_rates=RATES,
            gram=GRAM_WEIGHT,
            anchor=ANCHOR_WEIGHT,
        )
        print(summary)
        (directory / "train.json").write_text(json.dumps(summary, indent=2))
        torch.save(model.state_dict(), directory / "checkpoints" / "model.pt")
