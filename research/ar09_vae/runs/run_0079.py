"""Local FLUX.2 pair with a training-only DINOv2 probe inspired by KVAE-3.0."""

import json
import math
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from diffusers import AutoencoderKLFlux2
from interface import Autoencoder, Crops, Experiment
from torch import nn
from torch.utils.data import DataLoader, get_worker_info
from torch.utils.tensorboard import SummaryWriter
from torchmetrics.functional.image.lpips import _LPIPS, _normalize_tensor
from transformers import Dinov2Model

from stdev.paths import MODELS_DIRECTORY, TRAINING_DATA_DIRECTORY

WINDOW = 8
SEED = 0
SECONDS = 1800
BATCH = 4
SIZE = 256
LEARNING_RATE = 0.000005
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


class ChannelAffine(nn.Module):
    """Collapse calibrated first and second moments into trainable per-channel constants."""

    def __init__(self, source: nn.GroupNorm, stats: torch.Tensor | None) -> None:
        """Source group norm and optional training population moments [2,32]."""
        super().__init__()
        self.weight = nn.Parameter(torch.ones_like(source.weight))
        self.bias = nn.Parameter(torch.zeros_like(source.bias))
        if stats is not None:
            center, square = stats
            per_group = len(source.weight) // source.num_groups
            scale = (square - center.square() + source.eps).rsqrt()
            with torch.no_grad():
                self.weight.copy_(source.weight * scale.repeat_interleave(per_group))
                self.bias.copy_(source.bias - self.weight * center.repeat_interleave(per_group))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Pointwise affine transform of [B,C,H,W] features, preserving shape and dtype."""
        return torch.addcmul(
            self.bias.to(features.dtype)[None, :, None, None],
            self.weight.to(features.dtype)[None, :, None, None],
            features,
        )


class WindowAttention(nn.Module):
    """Reuse the pretrained projections inside fixed, padded windows without wraparound."""

    def __init__(self, source: nn.Module) -> None:
        super().__init__()
        self.affine = source.group_norm
        self.to_q = source.to_q
        self.to_k = source.to_k
        self.to_v = source.to_v
        self.to_out = source.to_out[0]
        self.heads = source.heads
        self.window = WINDOW

    def forward(
        self, hidden_states: torch.Tensor, temb: torch.Tensor | None = None
    ) -> torch.Tensor:
        """[B,C,H,W] hidden states to same shape, with no time embedding in this VAE."""
        batch, channels, height, width = hidden_states.shape
        size = self.window
        bottom, right = (-height) % size, (-width) % size
        states = self.affine(hidden_states)
        if bottom or right:
            states = functional.pad(states, (0, right, 0, bottom), mode="replicate")
        rows, columns = (height + bottom) // size, (width + right) // size
        windows = states.movedim(1, -1).reshape(batch, rows, size, columns, size, channels)
        tokens = windows.transpose(2, 3).reshape(-1, size * size, channels)
        query, key, value = [
            layer(tokens)
            .reshape(-1, size * size, self.heads, channels // self.heads)
            .transpose(1, 2)
            for layer in (self.to_q, self.to_k, self.to_v)
        ]
        attended = functional.scaled_dot_product_attention(query, key, value)
        output = self.to_out(attended.transpose(1, 2).reshape_as(tokens))
        update = output.reshape(batch, rows, columns, size, size, channels).transpose(2, 3)
        update = update.reshape(batch, height + bottom, width + right, channels)
        return hidden_states + update[:, :height, :width].movedim(-1, 1)


class LocalFlux(Autoencoder):
    """Initialize both directions locally and keep a raw 32-channel stochastic posterior."""

    def __init__(self, pretrained: bool = False) -> None:
        super().__init__()
        if pretrained:
            backbone = AutoencoderKLFlux2.from_pretrained(
                MODELS_DIRECTORY / "FLUX.2-klein-4B" / "vae", local_files_only=True
            )
            stats = torch.load(
                TRAINING_DATA_DIRECTORY / "ar09_flux2_calibration" / "moments_full.pt",
                weights_only=True,
                map_location="cpu",
            )
        else:
            backbone = AutoencoderKLFlux2()
            stats = {}
        self.encoder = backbone.encoder
        self.decoder = backbone.decoder
        self.quant_conv = backbone.quant_conv
        self.post_quant_conv = backbone.post_quant_conv
        norms = [
            (name, layer) for name, layer in self.named_modules() if isinstance(layer, nn.GroupNorm)
        ]
        assert len(norms) == 52
        for name, layer in norms:
            self.set_submodule(name, ChannelAffine(layer, stats[name] if pretrained else None))
        for middle in (self.encoder.mid_block, self.decoder.mid_block):
            assert len(middle.attentions) == 1
            middle.attentions[0] = WindowAttention(middle.attentions[0])
        assert not any(
            isinstance(layer, (nn.GroupNorm, nn.BatchNorm2d)) for layer in self.modules()
        )

    def posterior(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """RGB [B,3,H,W] in [-1,1] to raw means and log variances [B,32,H/8,W/8]."""
        mean, log_variance = self.quant_conv(self.encoder(image)).float().chunk(2, dim=1)
        return mean, log_variance.clamp(-18, 2)

    def reconstruct(self, latents: torch.Tensor) -> torch.Tensor:
        """Raw [B,32,h,w] latents to RGB [B,3,8h,8w] on the unclipped [-1,1] scale."""
        return self.decoder(self.post_quant_conv(latents))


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
            distance = distance + 0.3 * texture
    return distance


PROBE_WIDTH = 1152
PROBE_HEADS = 16
PROBE_DEPTH = 8
PROBE_HIDDEN = 2048
NOISE_LIMIT = 1.0
PROBE_WEIGHT = 1.5


class AlignmentBlock(nn.Module):
    """Time-modulated SiT residual block used only on the auxiliary branch."""

    def __init__(self) -> None:
        super().__init__()
        width = PROBE_WIDTH
        self.condition = nn.Linear(width, 6 * width)
        self.attention_norm = nn.LayerNorm(width, eps=1e-6, elementwise_affine=False)
        self.feedforward_norm = nn.LayerNorm(width, eps=1e-6, elementwise_affine=False)
        self.projections = nn.Linear(width, 3 * width)
        self.project = nn.Linear(width, width)
        self.feedforward = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(approximate="tanh"), nn.Linear(4 * width, width)
        )

    def forward(self, tokens: torch.Tensor, time_embedding: torch.Tensor) -> torch.Tensor:
        """[B,256,D] tokens and [B,D] noise embeddings to the next [B,256,D] features."""
        batch, length, width = tokens.shape
        shift, scale, gate, second_shift, second_scale, second_gate = (
            self.condition(time_embedding).unsqueeze(1).chunk(6, dim=2)
        )
        normalized = self.attention_norm(tokens).to(tokens.dtype) * (1 + scale) + shift
        projected = self.projections(normalized)
        query, key, value = (
            projected.view(batch, length, 3, PROBE_HEADS, width // PROBE_HEADS)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        attended = functional.scaled_dot_product_attention(query, key, value)
        tokens = tokens + gate * self.project(
            attended.transpose(1, 2).reshape(batch, length, width)
        )
        normalized = (
            self.feedforward_norm(tokens).to(tokens.dtype) * (1 + second_scale) + second_shift
        )
        return tokens + second_gate * self.feedforward(normalized)


class AlignmentProbe(nn.Module):
    """Predict frozen DINOv2-B patch directions from noisy 2×2 latent patches."""

    def __init__(self) -> None:
        super().__init__()
        width = PROBE_WIDTH
        assert width % PROBE_HEADS == 0 and width % 4 == 0
        self.patch = nn.Linear(128, width)
        coordinate = torch.arange(16, dtype=torch.float32)
        row, column = torch.meshgrid(coordinate, coordinate, indexing="ij")
        rates = torch.exp(-math.log(10000) * torch.arange(width // 4) / (width // 4))
        phase = torch.stack((column, row), dim=-1).reshape(1, 256, 2, 1) * rates
        self.register_buffer("position", torch.cat((phase.sin(), phase.cos()), dim=-1).flatten(2))
        self.register_buffer(
            "frequency", 1000 * torch.exp(-math.log(10000) * torch.arange(128) / 128)
        )
        self.embed_time = nn.Sequential(
            nn.Linear(256, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU()
        )
        self.blocks = nn.ModuleList(AlignmentBlock() for _ in range(PROBE_DEPTH))
        self.readout = nn.Sequential(
            nn.Linear(width, PROBE_HIDDEN),
            nn.SiLU(),
            nn.Linear(PROBE_HIDDEN, PROBE_HIDDEN),
            nn.SiLU(),
            nn.Linear(PROBE_HIDDEN, 768),
        )
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
        for layer in (self.embed_time[0], self.embed_time[2]):
            nn.init.normal_(layer.weight, std=0.02)
        for block in self.blocks:
            nn.init.zeros_(block.condition.weight)

    def forward(
        self, samples: torch.Tensor, time: torch.Tensor, noise: torch.Tensor
    ) -> torch.Tensor:
        """Posterior and white noise [B,32,32,32], t [B] in [0,1] to predicted [B,256,768] patches."""
        normalized = functional.batch_norm(samples, None, None, training=True)
        corrupted = torch.lerp(normalized, noise, time[:, None, None, None])
        patches = functional.pixel_unshuffle(corrupted, 2).flatten(2).transpose(1, 2)
        features = self.patch(patches)
        features = features + self.position.to(features.dtype)
        angles = time[:, None] * self.frequency
        condition = self.embed_time(torch.cat((angles.cos(), angles.sin()), dim=1))
        for block in self.blocks:
            features = block(features, condition)
        return self.readout(features).float()


class Run(Experiment):
    def get_name(self) -> str:
        return Path(__file__).stem

    def build(self) -> LocalFlux:
        return LocalFlux()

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
        model = LocalFlux(pretrained=True).to(**layout)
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
        teacher = (
            AutoencoderKLFlux2.from_pretrained(
                MODELS_DIRECTORY / "FLUX.2-small-decoder", local_files_only=True
            )
            .to(device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last)
            .eval()
            .requires_grad_(False)
        )
        del teacher.decoder
        dino = (
            Dinov2Model.from_pretrained(MODELS_DIRECTORY / "dinov2-base", local_files_only=True)
            .to(device="cuda", dtype=torch.bfloat16)
            .eval()
            .requires_grad_(False)
        )
        rgb_center = torch.tensor([0.485, 0.456, 0.406], device="cuda")[None, :, None, None]
        rgb_scale = torch.tensor([0.229, 0.224, 0.225], device="cuda")[None, :, None, None]
        torch.manual_seed(SEED + 2500)
        probe = AlignmentProbe().cuda()
        print("training-only probe parameters", sum(p.numel() for p in probe.parameters()))
        probe_rate = torch.zeros((), device="cuda")
        probe_optimizer = torch.optim.AdamW(
            probe.parameters(),
            lr=probe_rate,
            betas=(0.9, 0.99),
            weight_decay=0.01,
            capturable=True,
            fused=True,
        )
        torch.manual_seed(SEED + 3000)
        batch = next(stream).cuda()

        def step() -> torch.Tensor:
            """Return CUDA float32 scalars [total, L1, LPIPS, KL, norm, latent RMS, alignment, semantic loss, probe gradient norm]."""
            optimizer.zero_grad(set_to_none=True)
            probe_optimizer.zero_grad(set_to_none=True)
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
                    anchor, uncertainty = (
                        teacher.quant_conv(teacher.encoder(image.bfloat16()))
                        .float()
                        .chunk(2, dim=1)
                    )
                alignment = (mean - anchor).square().mean()
                total = total + 0.02 * alignment
                with torch.no_grad():
                    thumbnail = functional.interpolate(
                        image, size=224, mode="bicubic", align_corners=False, antialias=True
                    )
                    normalized = ((thumbnail * 0.5 + 0.5 - rgb_center) / rgb_scale).bfloat16()
                    reference = dino(normalized).last_hidden_state[:, 1:].float()
                time_fraction = torch.rand((len(image),), device=image.device) * NOISE_LIMIT
                prediction = probe(latents, time_fraction, torch.randn_like(latents))
                semantic = -functional.cosine_similarity(prediction, reference, dim=2).mean()
                total = total + PROBE_WEIGHT * semantic
            total.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            probe_norm = nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
            optimizer.step()
            probe_optimizer.step()
            return torch.stack(
                (
                    total,
                    pixel,
                    distance,
                    kl,
                    norm,
                    mean.square().mean().sqrt(),
                    alignment,
                    semantic,
                    probe_norm,
                )
            ).detach()

        for _ in range(4):
            step()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            metrics = step()
        graph.replay()
        for training in (optimizer, probe_optimizer):
            for state in training.state.values():
                for tensor in state.values():
                    tensor.zero_()
        writer = None if smoke else SummaryWriter(str(directory / "tensorboard"))
        torch.cuda.synchronize()
        started = time.monotonic()
        elapsed = 0.0
        count = 0
        next_report = 0.0
        tags = ("loss", "l1", "lpips", "kl", "norm", "rms", "alignment", "semantic", "probe_norm")
        while elapsed < SECONDS:
            progress = elapsed / SECONDS if not smoke else count / 32
            decay = min(1.0, max(0.01, (1 - progress) / 0.5))
            warmup = min(1.0, (count + 8) / 160)
            rate.fill_(LEARNING_RATE * warmup * decay)
            probe_rate.fill_(0.0001 * warmup * decay)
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
