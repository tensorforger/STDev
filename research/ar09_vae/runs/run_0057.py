"""Local paired fine-tune from the FLUX.2 full encoder and small decoder."""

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
GAN_WEIGHT = 0.01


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
                MODELS_DIRECTORY / "FLUX.2-small-decoder", local_files_only=True
            )
            stats = torch.load(
                TRAINING_DATA_DIRECTORY / "ar09_flux2_calibration" / "moments.pt",
                weights_only=True,
                map_location="cpu",
            )
        else:
            backbone = AutoencoderKLFlux2(decoder_block_out_channels=(96, 192, 384, 384))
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
        teacher = (
            Dinov2Model.from_pretrained(MODELS_DIRECTORY / "dinov2-small", local_files_only=True)
            .to(device="cuda", dtype=torch.bfloat16)
            .eval()
            .requires_grad_(False)
        )
        rgb_center = torch.tensor([0.485, 0.456, 0.406], device="cuda")[None, :, None, None]
        rgb_scale = torch.tensor([0.229, 0.224, 0.225], device="cuda")[None, :, None, None]
        torch.manual_seed(SEED + 3000)
        batch = next(stream).cuda()

        def step() -> torch.Tensor:
            """Return CUDA float32 scalars [total, L1, LPIPS, KL, GAN, hinge, norm, latent RMS, alignment]."""
            optimizer.zero_grad(set_to_none=True)
            challenger.zero_grad(set_to_none=True)
            image = batch.permute(0, 3, 1, 2).float().div(127.5).sub(1)
            with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
                mean, log_variance = model.posterior(image)
                latents = mean + torch.randn_like(mean) * (0.5 * log_variance).exp()
                kl = 0.5 * (mean.square() + log_variance.exp() - log_variance - 1).mean()
                result = model.reconstruct(latents).float()
                pixel = (result - image).abs().mean()
                distance = distance_vgg(perceptual, result, image)
                critic.requires_grad_(False)
                generator = -critic(result).float().mean()
                critic.requires_grad_(True)
                total = (
                    pixel + PERCEPTUAL_WEIGHT * distance + KL_WEIGHT * kl + adversarial * generator
                )
                with torch.no_grad():
                    rgb = functional.interpolate(
                        image, size=224, mode="bilinear", align_corners=False
                    )
                    normalized = ((rgb * 0.5 + 0.5 - rgb_center) / rgb_scale).bfloat16()
                    reference = teacher(normalized).last_hidden_state[:, 1:].float()
                canonical = functional.avg_pool2d(mean, 2).flatten(2).transpose(1, 2)
                tokens = functional.normalize(canonical, dim=-1)
                features = functional.normalize(reference, dim=-1)
                predicted = (tokens @ tokens.transpose(1, 2)).float()
                expected = (features @ features.transpose(1, 2)).float()
                alignment = functional.relu((predicted - expected).abs() - 0.25).mean()
                total = total + 0.30 * alignment
                real, fake = critic(torch.cat((image, result.detach()))).float().chunk(2)
                hinge = 0.5 * (functional.relu(1 - real).mean() + functional.relu(1 + fake).mean())
            total.backward()
            hinge.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            optimizer.step()
            challenger.step()
            return torch.stack(
                (
                    total,
                    pixel,
                    distance,
                    kl,
                    generator,
                    hinge,
                    norm,
                    mean.square().mean().sqrt(),
                    alignment,
                )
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
        tags = ("loss", "l1", "lpips", "kl", "generator", "hinge", "norm", "rms", "alignment")
        while elapsed < SECONDS:
            progress = elapsed / SECONDS if not smoke else count / 32
            decay = min(1.0, max(0.01, (1 - progress) / 0.5))
            warmup = min(1.0, (count + 8) / 160)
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
