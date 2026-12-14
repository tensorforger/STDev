"""Read each scale of the frozen RGB branch once per direction. Derived from 0016."""

import hashlib
import json
import math
import time
from collections.abc import Iterator
from pathlib import Path

import torch
from interface import (
    Autoencoder,
    Experiment,
    LocalKVAE,
    MixedCrops,
    ResnetBlock2D,
    apply_norm,
)
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from stdev.paths import research_run_directory

SEED = 0
SECONDS = 1800
PAIRED_STEPS = 8192
SIZE = 256
BATCH = 4
OPAQUE = 2
SPLIT = True
EXTRA = 4
ENCODER_FLOW = "read"
DECODER_FLOW = "read"
PERCEPTUAL = "none"
PREVIOUS = "0133"
FROZEN = True
ALPHA_RATE = 3e-4
KL_WEIGHT = 0.0001
ALPHA_WEIGHT = 1.0
HIDDEN_RANDOM = 0.0
WIDTHS = (16, 32, 64, 96)


def zero(module: nn.Conv2d) -> nn.Conv2d:
    nn.init.zeros_(module.weight)
    if module.bias is not None:
        nn.init.zeros_(module.bias)
    return module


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


class Read(nn.Module):
    """A zero-initialized local projection from the existing feature tensor."""

    def __init__(self, source: int, target: int, count: int, flow: str) -> None:
        super().__init__()
        assert flow in ("none", "read")
        self.projection = zero(nn.Conv2d(source, target, 1, bias=False)) if flow == "read" else None
        self.scale = count**-0.5

    def forward(self, side: torch.Tensor, color: torch.Tensor) -> torch.Tensor:
        """Combine [B,A,H,W] and [B,C,H,W] features without writing to color."""
        if self.projection is None:
            return side
        return side + self.scale * self.projection(color)


def residual(
    block: ResnetBlock2D,
    color: torch.Tensor,
    side: torch.Tensor,
    links: Iterator[Read],
    codes: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Read both residual steps on [B,C,H,W] RGB and [B,A,H,W] alpha, using optional [B,32,h,w] codes."""
    hidden = block.conv1(block.nonlinearity(apply_norm(block.norm1, color, codes)))
    side = next(links)(side, hidden)
    hidden = block.conv2(block.nonlinearity(apply_norm(block.norm2, hidden, codes)))
    if block.in_channels != block.out_channels:
        color = block.nin_shortcut(color)
    color = color + hidden
    return color, next(links)(side, color)


def middle(
    block: nn.Module,
    color: torch.Tensor,
    side: torch.Tensor,
    links: Iterator[Read],
    codes: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Read the local residual-attention path on [B,C,h,w] and [B,A,h,w], optional [B,32,h,w] codes."""
    for layer in block.children():
        if isinstance(layer, ResnetBlock2D):
            color, side = residual(layer, color, side, links, codes)
        else:
            color = layer(color)
            side = next(links)(side, color)
    return color, side


class AlphaCodec(nn.Module):
    """A separate opacity posterior conditioned on the original local KVAE features."""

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
        nn.init.constant_(self.to_code[-1].bias[EXTRA:], -8.0)
        encoder_shapes = ([128] * 5, [128] + [256] * 4, [256] + [512] * 4, [512] * 11)
        decoder_shapes = ([512] * 12, [512] * 7, [512] + [256] * 6, [256] + [128] * 7)
        self.encode_links = nn.ModuleList(
            Read(c, width, 1, ENCODER_FLOW if index == 0 else "none")
            for shapes, width in zip(encoder_shapes, widths, strict=True)
            for index, c in enumerate(shapes)
        )
        self.decode_links = nn.ModuleList(
            Read(c, width, 1, DECODER_FLOW if index == position else "none")
            for shapes, width, position in zip(
                decoder_shapes, reversed(widths), (5, 0, 0, 0), strict=True
            )
            for index, c in enumerate(shapes)
        )


class TransparentKVAE(Autoencoder):
    """Immutable AR09 RGB weights and an independently trained Gaussian side posterior."""

    def __init__(self, pretrained: bool = False) -> None:
        super().__init__()
        assert SPLIT and PREVIOUS and FROZEN
        self.rgb = LocalKVAE()
        if pretrained:
            path = (
                research_run_directory("ar09_vae", "run_" + PREVIOUS) / "checkpoints" / "model.pt"
            )
            self.rgb.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        self.rgb.requires_grad_(False)
        self.alpha = AlphaCodec()
        self.latent_channels = 32 + EXTRA
        self.separate = True

    @property
    def original(self) -> set[int]:
        return {id(p) for p in self.rgb.parameters()}

    def encode_parts(
        self, image: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Signed [B,4,H,W] RGBA to two raw Gaussian parameter pairs at [B,32 or K,H/8,W/8]."""
        encoder = self.rgb.encoder
        links = iter(self.alpha.encode_links)
        color = encoder.conv_in(image[:, :3].contiguous(memory_format=torch.channels_last))
        side = self.alpha.stem(image[:, 3:])
        for level, down in enumerate(encoder.down):
            side = next(links)(side, color)
            for block in down.block:
                color, side = residual(block, color, side, links)
            if level < 3:
                color = down.downsample(color)
                side = self.alpha.down[level](side)
        color, side = middle(encoder.mid, color, side, links)
        features = encoder.nonlinearity(encoder.norm_out(color))
        side = next(links)(side, features)
        assert next(links, None) is None
        mean, logvar = encoder.conv_out(features).float().chunk(2, dim=1)
        extra, variance = self.alpha.to_code(side).float().chunk(2, dim=1)
        return mean, logvar.clamp(-18, 2), extra, variance.clamp(-18, 2)

    def decode_parts(
        self, code: torch.Tensor, extra: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Raw [B,32,h,w] RGB and [B,K,h,w] side codes to signed RGB and alpha at 8h × 8w."""
        decoder = self.rgb.decoder
        links = iter(self.alpha.decode_links)
        code = code.contiguous(memory_format=torch.channels_last)
        color = decoder.conv_in(code)
        side = next(links)(self.alpha.from_code(extra), color)
        color, side = middle(decoder.mid, color, side, links, code)
        for index, level in enumerate((3, 2, 1, 0)):
            for block in decoder.up[level].block:
                color, side = residual(block, color, side, links, code)
            if level:
                color = decoder.up[level].upsample(color)
                side = next(links)(self.alpha.up[index](side), color)
        features = decoder.nonlinearity(decoder.norm_out(color, code))
        side = next(links)(side, features)
        assert next(links, None) is None
        return decoder.conv_out(features).float(), 1.0 + self.alpha.output(side).float()

    def posterior(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Signed [B,4,H,W] to raw mean and log variance [B,32+K,H/8,W/8]."""
        mean, logvar, extra, variance = self.encode_parts(image)
        return torch.cat((mean, extra), 1), torch.cat((logvar, variance), 1)

    def reconstruct(self, latents: torch.Tensor) -> torch.Tensor:
        """Raw [B,32+K,h,w] to unclamped signed straight RGBA [B,4,8h,8w]."""
        return torch.cat(self.decode_parts(latents[:, :32], latents[:, 32:]), 1)


def digest(values: torch.Tensor) -> str:
    """SHA-256 of a contiguous CPU copy of a numerical tensor of any shape."""
    return hashlib.sha256(
        values.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
    ).hexdigest()


TAGS = ("loss", "alpha_l1", "side_kl", "alpha_norm", "extra_kl", "extra_rms")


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
        new_rate = torch.zeros((), device="cuda")
        groups = [dict(params=new, lr=new_rate)]
        optimizer = torch.optim.AdamW(
            groups, betas=(0.9, 0.99), weight_decay=0.01, capturable=True, fused=True
        )
        initial = {k: t.detach().clone() for k, t in model.state_dict().items()}
        pixels, _ = next(stream)
        batch = pixels.cuda()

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
                rgb_mean, rgb_logvar, mean, logvar = model.encode_parts(image)
                noise = torch.randn((BATCH, 36, SIZE // 8, SIZE // 8), device="cuda")[
                    :, : model.latent_channels
                ]
                latents = mean + noise[:, 32:] * (0.5 * logvar).exp()
                channel_kl = 0.5 * (mean.square() + logvar.exp() - logvar - 1).mean((0, 2, 3))
                kl = channel_kl.sum() / 32
                rgb_codes = rgb_mean + noise[:, :32] * (0.5 * rgb_logvar).exp()
                _, result = model.decode_parts(rgb_codes, latents)
                opacity = (result - image[:, 3:]).abs().mean()
                total = ALPHA_WEIGHT * opacity + KL_WEIGHT * kl
            total.backward()
            side_norm = nn.utils.clip_grad_norm_(new, 1.0)
            optimizer.step()
            with torch.no_grad():
                return torch.stack(
                    (total, opacity, kl, side_norm, channel_kl.mean(), mean.square().mean().sqrt())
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
            new_rate.fill_(ALPHA_RATE * warm * decay)
            for _ in range(8):
                pixels, _ = next(stream)
                batch.copy_(pixels, non_blocking=True)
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
