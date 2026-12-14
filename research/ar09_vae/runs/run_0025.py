"""AR09 spatial port of AR08 run 0016 with locally padded shifted windows."""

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


WINDOW_SIZE = 16
TRANSFORMER_HEAD_DIM = 64
CONDITION_DIM = 1
MLP_HIDDEN = 4 * WIDTH
ROPE_BASE = 100.0
MASK_PADDING = True


def window_partition(tokens: torch.Tensor, window: int = WINDOW_SIZE) -> torch.Tensor:
    """
    args:
        tokens: [N, H, W, D]
    returns:
        windows: [N, windows, window * window, D]
    """
    count, height, width, dim = tokens.shape
    rows, columns = height // window, width // window
    tokens = tokens.reshape(count, rows, window, columns, window, dim).permute(0, 1, 3, 2, 4, 5)
    return tokens.reshape(count, rows * columns, window * window, dim)


def window_merge(
    windows: torch.Tensor, height: int, width: int, window: int = WINDOW_SIZE
) -> torch.Tensor:
    """
    args:
        windows: [N, windows, window * window, D]
    returns:
        tokens: [N, H, W, D]
    """
    count, _, _, dim = windows.shape
    rows, columns = height // window, width // window
    windows = windows.reshape(count, rows, columns, window, window, dim).permute(0, 1, 3, 2, 4, 5)
    return windows.reshape(count, height, width, dim)


def axial_rope_tables(
    coordinates: torch.Tensor, head_dim: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Axial rotary tables: the head_dim / 2 rotation pairs are split equally between the coordinate axes (the remainder
    is not rotated).

    args:
        coordinates: [L, A], float
    returns:
        cosine, sine: [L, head_dim / 2]
    """
    pairs = head_dim // 2
    axes = coordinates.shape[1]
    per_axis = pairs // axes
    frequencies = ROPE_BASE ** (-torch.arange(per_axis, dtype=torch.float32) / per_axis)
    angles = torch.cat(
        [coordinates[:, axis : axis + 1] * frequencies[None] for axis in range(axes)], dim=1
    )
    angles = functional.pad(angles, (0, pairs - angles.shape[1]))
    return angles.cos(), angles.sin()


def apply_rope(features: torch.Tensor, cosine: torch.Tensor, sine: torch.Tensor) -> torch.Tensor:
    """
    args:
        features: [N, heads, L, Dh]
        cosine, sine: [L, Dh / 2]
    returns:
        features: [N, heads, L, Dh]
    """
    cosine = cosine.to(features.dtype)
    sine = sine.to(features.dtype)
    even, odd = features[..., 0::2], features[..., 1::2]
    return torch.stack([even * cosine - odd * sine, even * sine + odd * cosine], dim=-1).flatten(-2)


def window_grid(size: int) -> torch.Tensor:
    """
    returns:
        coordinates: [size * size, 2] (row, column), float
    """
    return (
        torch.stack(torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij"), dim=-1)
        .reshape(-1, 2)
        .float()
    )


class TransformerBlock(nn.Module):
    """
    Spatial part of AR08 run_0016 with non-cyclic shifts for strict locality.
    """

    def __init__(self, dim: int, shift: bool) -> None:
        super().__init__()
        self.heads = dim // TRANSFORMER_HEAD_DIM
        self.shift = WINDOW_SIZE // 2 if shift else 0
        self.num_sublayers = 2
        self.modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(CONDITION_DIM, 3 * self.num_sublayers * dim)
        )
        nn.init.zeros_(self.modulation[1].weight)
        nn.init.zeros_(self.modulation[1].bias)
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.attention_output = nn.Linear(dim, dim)
        self.query_norm = nn.RMSNorm(TRANSFORMER_HEAD_DIM, eps=1e-6)
        self.key_norm = nn.RMSNorm(TRANSFORMER_HEAD_DIM, eps=1e-6)
        cosine, sine = axial_rope_tables(window_grid(WINDOW_SIZE), TRANSFORMER_HEAD_DIM)
        self.register_buffer("rope_cos", cosine, persistent=False)
        self.register_buffer("rope_sin", sine, persistent=False)
        self.feed_forward_input = nn.Linear(dim, MLP_HIDDEN)
        self.feed_forward_conv = nn.Conv2d(MLP_HIDDEN, MLP_HIDDEN, 3, padding=1, groups=MLP_HIDDEN)
        self.feed_forward_output = nn.Linear(MLP_HIDDEN, dim)

    def _attention(self, tokens: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
        """
        args:
            tokens: [N, H, W, D]
            valid: [N, H, W] bool or None
        returns:
            attended: [N, H, W, D]
        """
        count, height, width, dim = tokens.shape
        edge = self.shift
        if edge:
            tokens = functional.pad(tokens, (0, 0, edge, edge, edge, edge))
            if MASK_PADDING:
                if valid is None:
                    valid = torch.ones(
                        (count, height, width), device=tokens.device, dtype=torch.bool
                    )
                valid = functional.pad(valid, (edge, edge, edge, edge), value=False)
        windows = window_partition(self.qkv(tokens))
        num_windows, window_tokens = windows.shape[1], windows.shape[2]
        qkv = windows.reshape(
            count * num_windows, window_tokens, 3, self.heads, TRANSFORMER_HEAD_DIM
        ).permute(2, 0, 3, 1, 4)
        query = apply_rope(self.query_norm(qkv[0]), self.rope_cos, self.rope_sin)
        key = apply_rope(self.key_norm(qkv[1]), self.rope_cos, self.rope_sin)
        mask = None
        if valid is not None:
            mask = window_partition(valid[..., None]).reshape(
                count * num_windows, 1, 1, window_tokens
            )
        attended = functional.scaled_dot_product_attention(query, key, qkv[2], attn_mask=mask)
        attended = attended.permute(0, 2, 1, 3).reshape(count, num_windows, window_tokens, dim)
        attended = window_merge(
            self.attention_output(attended), height + 2 * edge, width + 2 * edge
        )
        return attended[:, edge : edge + height, edge : edge + width]

    def _feed_forward(
        self, tokens: torch.Tensor, valid: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Local MLP on [B,H,W,D], optional valid mask [B,H,W], output [B,H,W,D]."""
        hidden = self.feed_forward_input(tokens)
        if valid is not None:
            hidden = hidden * valid[..., None].to(hidden.dtype)
        hidden = hidden.permute(0, 3, 1, 2)
        hidden = self.feed_forward_conv(hidden).permute(0, 2, 3, 1)
        return self.feed_forward_output(functional.gelu(hidden, approximate="tanh"))

    def forward(self, tokens: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """
        args:
            tokens: [B, H, W, D]
            condition: [B, CONDITION_DIM]
        returns:
            tokens: [B, H, W, D]
        """
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = self.modulation(condition)[
            :, None, None, :
        ].chunk(6, dim=-1)
        tokens = tokens + gate_a * self._attention(self.norm(tokens) * (1 + scale_a) + shift_a)
        return tokens + gate_f * self._feed_forward(self.norm(tokens) * (1 + scale_f) + shift_f)


class SteppeTrunk(nn.Module):
    """Feed the original conditional blocks a constant in this unconditional VAE."""

    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            TransformerBlock(WIDTH, shift=index % 2 == 1) for index in range(4)
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Map [B,D,H,W] features through a padded window grid, preserving shape."""
        batch, _, height, width = features.shape
        tokens = functional.pad(
            features, (0, -width % WINDOW_SIZE, 0, -height % WINDOW_SIZE)
        ).movedim(1, -1)
        condition = features.new_ones((batch, CONDITION_DIM))
        for block in self.blocks:
            tokens = block(tokens, condition)
        return tokens[:, :height, :width].movedim(-1, 1)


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
            SteppeTrunk(),
            nn.Conv2d(WIDTH, 64, 1),
        )
        torch.manual_seed(SEED + 1000)
        self.decoder = nn.Sequential(
            nn.Conv2d(32, WIDTH, 1),
            SteppeTrunk(),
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
