"""Store 4x4 averages with interpolated learned, constant-preserving opacity residuals. Derived from 0004."""

import hashlib
import json
import math
import time
from collections.abc import Iterator
from pathlib import Path

import torch
import torch.nn.functional as functional
from interface import (
    Autoencoder,
    DecoderSpatialNorm2D,
    Experiment,
    LocalKVAE,
    MixedCrops,
    global_rgb_encoder,
)
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchmetrics.functional.image.lpips import _LPIPS, _normalize_tensor

from stdev.paths import research_run_directory

SEED = 0
SECONDS = 1800
PAIRED_STEPS = 8192
SIZE = 256
BATCH = 4
OPAQUE = 2
SPLIT = True
EXTRA = 4
ENCODER_FLOW = "none"
DECODER_FLOW = "none"
PERCEPTUAL = "none"
PREVIOUS = ""
FROZEN = False
RATE = 5e-6
ALPHA_RATE = 3e-4
KL_WEIGHT = 0.0001
ALIGNMENT = 0.02
ALPHA_WEIGHT = 1.0
AUX_WEIGHT = 0.25
GRAM = 2.4
HIDDEN_RANDOM = 0.0
WIDTHS = (16, 32, 64, 96)


def zero(module: nn.Conv2d) -> nn.Conv2d:
    nn.init.zeros_(module.weight)
    if module.bias is not None:
        nn.init.zeros_(module.bias)
    return module


class Widen(nn.Module):
    """Expand a pretrained convolution at its input with zero new weights."""

    def __init__(self, layer: nn.Conv2d, extra: int) -> None:
        super().__init__()
        self.old = layer
        self.new = zero(
            nn.Conv2d(
                extra, layer.out_channels, layer.kernel_size, padding=layer.padding, bias=False
            )
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """[B,32+extra,h,w] codes to [B,C,h,w] features."""
        return self.old(z[:, :32]) + self.new(z[:, 32:])


class Residual(nn.Module):
    """Local convolutional refinement with a bounded initial residual scale."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """[B,C,h,w] to features of the same size."""
        return features + self.layers(features)


class FeatureExchange(nn.Module):
    """Project both directions from the same input pair, within a single resolution."""

    def __init__(self, rgb: int, side: int, flow: str) -> None:
        super().__init__()
        assert flow in ("none", "read", "write", "both")
        self.read = zero(nn.Conv2d(rgb, side, 1, bias=False)) if flow in ("read", "both") else None
        self.write = (
            zero(nn.Conv2d(side, rgb, 1, bias=False)) if flow in ("write", "both") else None
        )

    def forward(self, color: torch.Tensor, side: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Paired [B,C,H,W] and [B,A,H,W] to updates at the same shapes and positions."""
        left = color if self.write is None else color + self.write(side)
        right = side if self.read is None else side + self.read(color)
        return left, right


def coarse_opacity(image: torch.Tensor) -> torch.Tensor:
    """Map signed opacity [B,1,H,W] to four quarter-resolution samples stored at [B,4,H/8,W/8]."""
    return functional.pixel_unshuffle(functional.avg_pool2d(image.float(), 4, 4), 2)


def smooth_opacity(codes: torch.Tensor) -> torch.Tensor:
    """Decode the first four [B,C,h,w] channels to a continuous bilinear [B,1,8h,8w] field."""
    field = functional.pixel_shuffle(codes[:, :4].float(), 2)
    return functional.interpolate(field, scale_factor=4, mode="bilinear", align_corners=False)


def details(codes: torch.Tensor) -> torch.Tensor:
    """Remove a local reference level from [B,C,h,w] raw codes, preserving all detail channels."""
    base = codes[:, :4].float()
    reference = functional.avg_pool2d(base.mean(1, keepdim=True), 3, 1, 1, count_include_pad=False)
    return torch.cat((base - reference, codes[:, 4:].float()), 1).to(codes.dtype)


class AlphaCodec(nn.Module):
    """An independent stochastic 8× convolutional codec, with optional local feature exchange."""

    def __init__(self) -> None:
        super().__init__()
        widths = WIDTHS
        self.stem = nn.Conv2d(1, widths[0], 3, padding=1)
        self.down = nn.ModuleList(
            nn.Sequential(nn.PixelUnshuffle(2), nn.Conv2d(a * 4, b, 1), Residual(b))
            for a, b in zip(widths, widths[1:])
        )
        self.up = nn.ModuleList(
            nn.Sequential(Residual(b), nn.Conv2d(b, a * 4, 3, padding=1), nn.PixelShuffle(2))
            for a, b in reversed(list(zip(widths, widths[1:])))
        )
        self.output = nn.Sequential(
            Residual(widths[0]), nn.SiLU(), zero(nn.Conv2d(widths[0], 1, 3, padding=1))
        )
        self.to_code = nn.Sequential(
            Residual(widths[-1]), nn.SiLU(), nn.Conv2d(widths[-1], 2 * EXTRA, 3, padding=1)
        )
        self.from_code = nn.Sequential(
            nn.Conv2d(EXTRA, widths[-1], 3, padding=1), Residual(widths[-1])
        )
        assert SPLIT and EXTRA >= 4 and ENCODER_FLOW == DECODER_FLOW == "none"
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                layer.register_parameter("bias", None)
        nn.init.zeros_(self.to_code[-1].weight)
        self.encode_links = nn.ModuleList(
            FeatureExchange(a, b, ENCODER_FLOW)
            for a, b in zip((128, 128, 256, 512), widths, strict=True)
        )
        self.decode_links = nn.ModuleList(
            FeatureExchange(a, b, DECODER_FLOW)
            for a, b in zip((512, 512, 512, 256), reversed(widths), strict=True)
        )


class TransparentKVAE(Autoencoder):
    """A full RGB KVAE plus a shared or dedicated posterior for opacity."""

    def __init__(self, pretrained: bool = False) -> None:
        super().__init__()
        self.rgb = LocalKVAE(pretrained=pretrained and not PREVIOUS)
        if pretrained and PREVIOUS:
            file = (
                research_run_directory("ar09_vae", "run_" + PREVIOUS) / "checkpoints" / "model.pt"
            )
            self.rgb.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
        old = {id(p) for p in self.rgb.parameters()}
        self.latent_channels = 32 + EXTRA
        self.separate = SPLIT
        self.rgb.requires_grad_(not FROZEN)
        if SPLIT:
            self.alpha = AlphaCodec()
        else:
            self.alpha_input = zero(nn.Conv2d(1, 128, 3, padding=1, bias=False))
            self.alpha_output = zero(nn.Conv2d(128, 1, 3, padding=1))
            if EXTRA:
                self.extension = nn.Conv2d(512, EXTRA * 2, 3, padding=1)
                nn.init.constant_(self.extension.bias[EXTRA:], -8.0)
                self.rgb.decoder.conv_in = Widen(self.rgb.decoder.conv_in, EXTRA)
                for layer in list(self.rgb.decoder.modules()):
                    if isinstance(layer, DecoderSpatialNorm2D):
                        layer.conv_y = Widen(layer.conv_y, EXTRA)
                        layer.conv_b = Widen(layer.conv_b, EXTRA)

        self.original_names = {name for name, p in self.named_parameters() if id(p) in old}

    @property
    def original(self) -> set[int]:
        return {id(p) for name, p in self.named_parameters() if name in self.original_names}

    def posterior(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Straight RGBA [B,4,H,W] in [-1,1] to raw means and log variances [B,C,H/8,W/8]."""
        encoder = self.rgb.encoder
        color = encoder.conv_in(image[:, :3].contiguous(memory_format=torch.channels_last))
        if SPLIT:
            base = coarse_opacity(image[:, 3:])
            high = image[:, 3:].float() - smooth_opacity(base)
            side = self.alpha.stem(high.to(image.dtype))
        else:
            color = color + self.alpha_input(image[:, 3:] - 1)
        for level, down in enumerate(encoder.down):
            if SPLIT:
                color, side = self.alpha.encode_links[level](color, side)
            for block in down.block:
                color = block(color)
            if level < 3:
                color = down.downsample(color)
                if SPLIT:
                    side = self.alpha.down[level](side)
        features = encoder.nonlinearity(encoder.norm_out(encoder.mid(color)))
        mean, logvar = encoder.conv_out(features).float().chunk(2, dim=1)
        if EXTRA:
            extra = self.alpha.to_code(side) if SPLIT else self.extension(features)
            extra_mean, extra_logvar = extra.float().chunk(2, dim=1)
            extra_mean = torch.cat((extra_mean[:, :4] + base, extra_mean[:, 4:]), 1)
            extra_logvar = extra_logvar - 8.0
            mean = torch.cat((mean, extra_mean), 1)
            logvar = torch.cat((logvar, extra_logvar), 1)
        return mean, logvar.clamp(-18, 2)

    def reconstruct(self, latents: torch.Tensor) -> torch.Tensor:
        """Raw [B,C,h,w] samples to straight RGBA [B,4,8h,8w], unclipped in [-1,1] units."""
        decoder = self.rgb.decoder
        if SPLIT:
            code = latents[:, :32].contiguous(memory_format=torch.channels_last)
            side = self.alpha.from_code(details(latents[:, 32:]))
        else:
            code = latents
        color = decoder.mid(decoder.conv_in(code), zq=code)
        for index, level in enumerate((3, 2, 1, 0)):
            if SPLIT:
                color, side = self.alpha.decode_links[index](color, side)
            for block in decoder.up[level].block:
                color = block(color, code)
            if level:
                color = decoder.up[level].upsample(color)
                if SPLIT:
                    side = self.alpha.up[index](side)
        features = decoder.nonlinearity(decoder.norm_out(color, code))
        rgb = decoder.conv_out(features)
        alpha = self.alpha.output(side) if SPLIT else self.alpha_output(features)
        return torch.cat((rgb.float(), smooth_opacity(latents[:, 32:]) + alpha.float()), 1)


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
            distance = distance + GRAM * texture
    return distance


def losses(
    perceptual: _LPIPS, result: torch.Tensor, image: torch.Tensor, trusted: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    """Two [B,4,H,W] tensors in [-1,1] and [B] confidence flags to scalar reconstruction losses."""
    alpha = (image[:, 3:] + 1) * 0.5
    support = alpha * (trusted[:, None, None, None] | (alpha == 1))
    original = image[:, :3] * support
    predicted = result[:, :3] * support
    pixel = (predicted - original).abs().mean()
    opacity = (result[:, 3:] - image[:, 3:]).abs().mean()
    rgb = distance_vgg(perceptual, predicted, original)
    auxiliary = pixel.new_zeros(())
    if PERCEPTUAL == "rga":
        reference = torch.cat((original[:, :2], image[:, 3:]), 1)
        comparison = torch.cat((predicted[:, :2], result[:, 3:]), 1)
    elif PERCEPTUAL == "aaa":
        reference = image[:, 3:].expand(-1, 3, -1, -1)
        comparison = result[:, 3:].expand(-1, 3, -1, -1)
    elif PERCEPTUAL == "composite":
        background = torch.rand((len(image), 3, 1, 1), device="cuda") * 2 - 1
        trustworthy = trusted[:, None, None, None] | (alpha == 1)
        foreground = image[:, :3] * trustworthy
        restored = result[:, :3] * trustworthy
        reference = alpha * foreground + (1 - alpha) * background
        guessed = (result[:, 3:] + 1) * 0.5
        comparison = guessed * restored + (1 - guessed) * background
    if PERCEPTUAL != "none":
        auxiliary = distance_vgg(perceptual, comparison[OPAQUE:], reference[OPAQUE:])
    return pixel, opacity, rgb, auxiliary


def digest(values: torch.Tensor) -> str:
    """SHA-256 of a contiguous CPU copy of a numerical tensor of any shape."""
    return hashlib.sha256(
        values.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
    ).hexdigest()


TAGS = (
    "loss",
    "rgb_l1",
    "alpha_l1",
    "perceptual",
    "auxiliary",
    "kl",
    "rgb_norm",
    "alpha_norm",
    "rms",
    "alignment",
    "extra_kl",
    "extra_rms",
)


class Run(Experiment):
    def get_name(self) -> str:
        return Path(__file__).stem

    def build(self) -> TransparentKVAE:
        return TransparentKVAE()

    def train(self, smoke_mode: bool = False) -> None:
        torch.manual_seed(SEED)
        directory = self.directory(smoke_mode)
        (directory / "checkpoints").mkdir(exist_ok=True, parents=True)
        dataset = MixedCrops(SEED, BATCH, OPAQUE, HIDDEN_RANDOM)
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
        perceptual = _LPIPS(net="vgg").requires_grad_(False).eval().to(**layout)
        anchor = (
            global_rgb_encoder(SIZE).to(dtype=torch.bfloat16, **layout)
            if ALIGNMENT and not FROZEN
            else None
        )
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
        old_rate = torch.zeros((), device="cuda")
        new_rate = torch.zeros((), device="cuda")
        groups = [dict(params=new, lr=new_rate)]
        if not FROZEN:
            groups.append(dict(params=original, lr=old_rate))
        optimizer = torch.optim.AdamW(
            groups, betas=(0.9, 0.99), weight_decay=0.01, capturable=True, fused=True
        )
        initial = {k: t.detach().clone() for k, t in model.state_dict().items()}
        pixels, flags = next(stream)
        batch = pixels.cuda()
        trusted = flags.cuda()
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

        def step() -> torch.Tensor:
            """Return detached CUDA FP32 scalar training diagnostics in TAGS order."""
            optimizer.zero_grad(set_to_none=True)
            image = batch.permute(0, 3, 1, 2).float() / 127.5 - 1
            with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
                mean, logvar = model.posterior(image)
                noise = torch.randn((BATCH, 36, SIZE // 8, SIZE // 8), device="cuda")[
                    :, : model.latent_channels
                ]
                latents = mean + noise * (0.5 * logvar).exp()
                channel_kl = 0.5 * (mean.square() + logvar.exp() - logvar - 1).mean((0, 2, 3))
                kl = channel_kl.sum() / 32
                result = model.reconstruct(latents).float()
                pixel, opacity, rgb, auxiliary = losses(perceptual, result, image, trusted)
                alignment = pixel.new_zeros(())
                if anchor is not None:
                    with torch.no_grad():
                        target = anchor(image[:OPAQUE, :3].bfloat16()).float().chunk(2, dim=1)[0]
                    alignment = (mean[:OPAQUE, :32] - target).square().mean()
                total = (
                    pixel
                    + ALPHA_WEIGHT * opacity
                    + 0.25 * rgb
                    + AUX_WEIGHT * auxiliary
                    + KL_WEIGHT * kl
                    + ALIGNMENT * alignment
                )
            total.backward()
            rgb_norm = (
                nn.utils.clip_grad_norm_(original, 1.0) if not FROZEN else total.new_zeros(())
            )
            side_norm = nn.utils.clip_grad_norm_(new, 1.0)
            optimizer.step()
            with torch.no_grad():
                extra_kl = channel_kl[32:].mean() if EXTRA else total.new_zeros(())
                extra_rms = mean[:, 32:].square().mean().sqrt() if EXTRA else total.new_zeros(())
                return torch.stack(
                    (
                        total,
                        pixel,
                        opacity,
                        rgb,
                        auxiliary,
                        kl,
                        rgb_norm,
                        side_norm,
                        mean[:, :32].square().mean().sqrt(),
                        alignment,
                        extra_kl,
                        extra_rms,
                    )
                ).detach()

        for _ in range(4):
            step()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            metrics = step()
        graph.replay()
        model.load_state_dict(initial)
        del initial
        for state in optimizer.state.values():
            for tensor in state.values():
                tensor.zero_()
        torch.cuda.manual_seed(SEED + 3000)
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
            old_rate.fill_(RATE * warm * decay)
            new_rate.fill_(ALPHA_RATE * warm * decay)
            for _ in range(8):
                pixels, flags = next(stream)
                batch.copy_(pixels, non_blocking=True)
                trusted.copy_(flags, non_blocking=True)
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
