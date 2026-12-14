"""Fine-tune a grayscale copy of RGB 0133 with 32 opacity coordinates from the two-copy baseline 0028. Derived from 0015."""

import hashlib
import json
import math
import time
from collections.abc import Iterator
from pathlib import Path

import torch
from interface import (
    Autoencoder,
    DecoderSpatialNorm2D,
    Experiment,
    LocalKVAE,
    MixedCrops,
)
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from stdev.paths import TRAINING_DATA_DIRECTORY, research_run_directory

SEED = 0
SECONDS = 1800
PAIRED_STEPS = 8192
SIZE = 256
BATCH = 4
OPAQUE = 2
SPLIT = True
EXTRA = 32
ENCODER_FLOW = "none"
DECODER_FLOW = "none"
PERCEPTUAL = "none"
PREVIOUS = "0133"
FROZEN = True
ALPHA_RATE = 5e-6
KL_WEIGHT = 0.0001
ALPHA_WEIGHT = 1.0
HIDDEN_RANDOM = 0.0
BASIS = "raw"


class AlphaCodec(LocalKVAE):
    """Prune the transmitted opacity coordinates and every layer which consumes them."""

    def __init__(self, pretrained: bool) -> None:
        super().__init__()
        if pretrained:
            prior = (
                research_run_directory("ar09_vae", "run_" + PREVIOUS) / "checkpoints" / "model.pt"
            )
            self.load_state_dict(
                torch.load(prior, map_location="cpu", weights_only=True, mmap=True)
            )
        if EXTRA < 32:
            if pretrained:
                record = torch.load(
                    TRAINING_DATA_DIRECTORY / "ar10_gray_0133" / "basis.pt",
                    map_location="cpu",
                    weights_only=True,
                )
                assert (
                    record["weights"]
                    == "385f2e47bee090ec9f808ac88976d12107d02836f911b454bcb8997b55d856b3"
                )
                rotation = record["raw"]["basis"][:EXTRA]
                correction = record["raw"]["bias_correction"][:EXTRA]
            else:
                rotation = torch.eye(32)[:EXTRA]
                correction = torch.zeros(EXTRA)
            self.prune(rotation, correction)

    @torch.no_grad()
    def prune(self, rotation: torch.Tensor, correction: torch.Tensor) -> None:
        """Fold [K,32] orthonormal rows and [K] log variance offsets into pretrained convolutions."""
        assert 0 < EXTRA < 32 and rotation.shape == (EXTRA, 32)
        torch.testing.assert_close(rotation @ rotation.T, torch.eye(EXTRA), atol=1e-6, rtol=1e-5)
        head = self.encoder.conv_out
        replacement = nn.Conv2d(head.in_channels, 2 * EXTRA, 3, padding=1)
        mapping = torch.block_diag(rotation, rotation.square())
        replacement.weight.copy_((mapping @ head.weight.flatten(1)).reshape_as(replacement.weight))
        replacement.bias.copy_(mapping @ head.bias)
        replacement.bias[EXTRA:].add_(correction)
        self.encoder.conv_out = replacement
        self.decoder.conv_in = self.narrow(self.decoder.conv_in, rotation)
        count = 0
        for layer in list(self.decoder.modules()):
            if isinstance(layer, DecoderSpatialNorm2D):
                layer.conv_y = self.narrow(layer.conv_y, rotation)
                layer.conv_b = self.narrow(layer.conv_b, rotation)
                count += 1
        assert count == 25

    @staticmethod
    def narrow(layer: nn.Conv2d, rotation: torch.Tensor) -> nn.Conv2d:
        """Fold a [K,32] projection transpose into the input axis of a 32-channel convolution."""
        assert layer.in_channels == 32 and layer.groups == 1 and layer.stride == (1, 1)
        result = nn.Conv2d(
            EXTRA,
            layer.out_channels,
            layer.kernel_size,
            padding=layer.padding,
            padding_mode=layer.padding_mode,
        )
        result.weight.copy_(torch.einsum("ocij,kc->okij", layer.weight, rotation))
        result.bias.copy_(layer.bias)
        return result

    def encode(self, alpha: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Signed [B,1,H,W] to raw means and log variances [B,K,H/8,W/8]."""
        return self.posterior(
            alpha.expand(-1, 3, -1, -1).contiguous(memory_format=torch.channels_last)
        )

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """Raw [B,K,h,w] codes to signed [B,1,8h,8w] opacity by averaging before any clamp."""
        decoded = self.reconstruct(codes.contiguous(memory_format=torch.channels_last))
        return decoded.float().mean(1, keepdim=True)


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
        self.alpha = AlphaCodec(pretrained)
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
        tail = torch.Generator(device="cuda").manual_seed(SEED + 4090)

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
                tail_noise = torch.randn(
                    (BATCH, 16, SIZE // 8, SIZE // 8), device="cuda", generator=tail
                )
                noise = torch.cat((shared, extension, tail_noise), dim=1)[
                    :, : model.latent_channels
                ]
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
        graph.register_generator_state(tail)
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
        tail.manual_seed(SEED + 4090)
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
