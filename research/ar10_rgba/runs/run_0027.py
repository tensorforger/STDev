"""Study 16 opacity coordinates with aligned weights and posterior draws. Derived from 0015."""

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
EXTRA = 16
ENCODER_FLOW = "none"
DECODER_FLOW = "none"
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
            Residual(widths[-1]), nn.SiLU(), nn.Conv2d(widths[-1], 8, 3, padding=1)
        )
        self.from_code = nn.Sequential(nn.Conv2d(4, widths[-1], 3, padding=1), Residual(widths[-1]))
        nn.init.constant_(self.to_code[-1].bias[4:], -8.0)
        if EXTRA != 4:
            self.resize_code(widths[-1])
        self.encode_links = nn.ModuleList()
        self.decode_links = nn.ModuleList()

    def encode(self, alpha: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Signed [B,1,H,W] opacity to mean and clamped log variance [B,K,H/8,W/8]."""
        side = self.stem(alpha)
        for stage in self.down:
            side = stage(side)
        mean, logvar = self.to_code(side).float().chunk(2, dim=1)
        return mean, logvar.clamp(-18, 2)

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """Raw side codes [B,K,h,w] to unclamped signed opacity [B,1,8h,8w]."""
        side = self.from_code(codes)
        for stage in self.up:
            side = stage(side)
        return 1.0 + self.output(side).float()

    @torch.no_grad()
    def resize_code(self, width: int) -> None:
        """Share the four-channel initialization and zero any additional decoder inputs."""
        common = min(4, EXTRA)
        assert 8 <= EXTRA <= 16
        first = nn.Conv2d(width, 16, 3, padding=1)
        second = nn.Conv2d(width, 16, 3, padding=1)
        output = nn.Conv2d(width, 2 * EXTRA, 3, padding=1)
        projection = nn.Conv2d(EXTRA, width, 3, padding=1)
        for part in range(2):
            target = part * EXTRA
            prior = self.to_code[-1]
            output.weight[target : target + 4].copy_(prior.weight[4 * part : 4 * part + 4])
            output.bias[target : target + 4].copy_(prior.bias[4 * part : 4 * part + 4])
            start = 8 * part + 4
            output.weight[target + 4 : target + 8].copy_(first.weight[start : start + 4])
            output.bias[target + 4 : target + 8].copy_(first.bias[start : start + 4])
            start = 8 * part
            output.weight[target + 8 : target + EXTRA].copy_(
                second.weight[start : start + EXTRA - 8]
            )
            output.bias[target + 8 : target + EXTRA].copy_(second.bias[start : start + EXTRA - 8])
        output.bias[EXTRA:].fill_(-8.0)
        projection.weight.zero_()
        projection.weight[:, :common].copy_(self.from_code[0].weight[:, :common])
        projection.bias.copy_(self.from_code[0].bias)
        self.to_code[-1] = output
        self.from_code[0] = projection


class TransparentKVAE(Autoencoder):
    """Immutable AR09 RGB weights and an independently trained Gaussian side posterior."""

    def __init__(self, pretrained: bool = False) -> None:
        super().__init__()
        assert SPLIT and PREVIOUS and FROZEN and ENCODER_FLOW == DECODER_FLOW == "none"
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

    def posterior(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Signed straight RGBA [B,4,H,W] to raw mean and log variance [B,32+K,H/8,W/8]."""
        mean, logvar = self.rgb.posterior(
            image[:, :3].contiguous(memory_format=torch.channels_last)
        )
        extra, variance = self.alpha.encode(image[:, 3:])
        return torch.cat((mean, extra), 1), torch.cat((logvar, variance), 1)

    def reconstruct(self, latents: torch.Tensor) -> torch.Tensor:
        """Raw samples [B,32+K,h,w] to unclamped signed straight RGBA [B,4,8h,8w]."""
        rgb = self.rgb.reconstruct(latents[:, :32].contiguous(memory_format=torch.channels_last))
        alpha = self.alpha.decode(latents[:, 32:])
        return torch.cat((rgb.float(), alpha), 1)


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

        additional = torch.Generator(device="cuda").manual_seed(SEED + 4089)

        def step() -> torch.Tensor:
            """Return detached CUDA FP32 scalar training diagnostics in TAGS order."""
            optimizer.zero_grad(set_to_none=True)
            image = batch.permute(0, 3, 1, 2).float() / 127.5 - 1
            with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
                mean, logvar = model.alpha.encode(image[:, 3:])
                shared = torch.randn((BATCH, 36, SIZE // 8, SIZE // 8), device="cuda")
                extension = torch.randn(
                    (BATCH, 12, SIZE // 8, SIZE // 8), device="cuda", generator=additional
                )
                noise = torch.cat((shared, extension[:, : model.latent_channels - 36]), dim=1)
                latents = mean + noise[:, 32:] * (0.5 * logvar).exp()
                channel_kl = 0.5 * (mean.square() + logvar.exp() - logvar - 1).mean((0, 2, 3))
                kl = channel_kl.sum() / 32
                result = model.alpha.decode(latents)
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
        graph.register_generator_state(additional)
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            metrics = step()
        graph.replay()
        model.load_state_dict(initial)
        del initial
        for state in optimizer.state.values():
            for tensor in state.values():
                tensor.zero_()
        torch.cuda.manual_seed(SEED + 3000)
        additional.manual_seed(SEED + 4089)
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
            if count in (65536, 262144, 524288) and not smoke:
                torch.save(
                    dict(
                        alpha=model.alpha.state_dict(),
                        steps=count,
                        batch=digest(pixels),
                        seconds=elapsed,
                    ),
                    directory / "checkpoints" / f"side_{count}.pt",
                )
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
