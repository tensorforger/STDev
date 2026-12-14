"""Retain 1/2 width throughout the grayscale VAE with 16 opacity coordinates. Derived from 0030."""

import hashlib
import json
import math
import time
from collections.abc import Iterator
from pathlib import Path

import torch
from interface import (
    Autoencoder,
    ChannelAffine,
    DecoderSpatialNorm2D,
    Experiment,
    LocalKVAE,
    MixedCrops,
    PXSDownsample,
    PXSUpsample,
    ResnetBlock2D,
    SpatialSelfAttention2D,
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
EXTRA = 16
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
TRUNK_DIVISOR = 2
TRUNK_BRANCH = "both"
SHRINK = 2
REDUCE_DEPTH = 0
REDUCE_IN = "both"
REGRESS = True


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
        self.shrink(pretrained)
        self.narrow_trunk(pretrained)

    @staticmethod
    def select_affine(layer: nn.Module, indices: torch.Tensor) -> None:
        """Keep [K] selected channels in a spatial decoder modulation or local encoder affine."""
        if isinstance(layer, DecoderSpatialNorm2D):
            layer.conv_y = AlphaCodec.select_outputs(layer.conv_y, indices)
            layer.conv_b = AlphaCodec.select_outputs(layer.conv_b, indices)
            layer = layer.norm_layer
        assert isinstance(layer, ChannelAffine)
        layer.weight = nn.Parameter(layer.weight[indices])
        layer.bias = nn.Parameter(layer.bias[indices])

    @staticmethod
    def narrow_attention(
        layer: SpatialSelfAttention2D, kept: torch.Tensor, lift: torch.Tensor | None
    ) -> None:
        """Refactor local attention on [K] channels with an optional [C,K] raw input lift."""
        width = len(kept)
        q, k, v, p = [nn.Conv2d(width, width, 1) for _ in range(4)]
        if lift is not None:
            full = len(lift)
            assert lift.shape == (full, width)
            gamma = layer.norm.weight.double()
            offset = layer.norm.bias.double()
            x = gamma[:, None] * lift.double()

            def combine(projection: nn.Conv2d) -> tuple[torch.Tensor, torch.Tensor]:
                """Compose [C,C] pointwise weights with the channel affine and [C,K] input lift."""
                weight = projection.weight[:, :, 0, 0].double()
                return weight @ x, weight @ offset + projection.bias.double()

            query, bias = combine(layer.q)
            key, _ = combine(layer.k)
            value, constant = combine(layer.v)
            product = torch.cat((query, bias[:, None]), 1).T @ key
            left, scale, right = torch.linalg.svd(
                product * (width / full) ** 0.5, full_matrices=False
            )
            first = left * scale.sqrt()
            q.weight[:, :, 0, 0].copy_(first[:-1].T)
            q.bias.copy_(first[-1])
            k.weight[:, :, 0, 0].copy_(scale.sqrt()[:, None] * right)
            k.bias.zero_()
            last = layer.proj_out.weight[kept, :, 0, 0].double()
            left, scale, right = torch.linalg.svd(last @ value, full_matrices=False)
            v.weight[:, :, 0, 0].copy_(scale.sqrt()[:, None] * right)
            v.bias.zero_()
            p.weight[:, :, 0, 0].copy_(left * scale.sqrt())
            p.bias.copy_(last @ constant + layer.proj_out.bias[kept].double())
        layer.q, layer.k, layer.v, layer.proj_out = q, k, v, p
        layer.norm.weight = nn.Parameter(torch.ones(width))
        layer.norm.bias = nn.Parameter(torch.zeros(width))

    @staticmethod
    def fuse_resample(module: nn.Module, pretrained: bool) -> nn.Conv2d:
        """Fold the skip and output projection into one spatial convolution."""
        down = isinstance(module, PXSDownsample)
        assert down or isinstance(module, PXSUpsample)
        spatial = module.spatial_conv
        width = spatial.in_channels
        assert spatial.padding_mode == "zeros"
        conv = nn.Conv2d(width, width, 3, padding=1, stride=spatial.stride)
        if pretrained:
            weight = spatial.weight.double().clone()
            center = torch.arange(width)
            if down:
                weight[center, center, 1:, 1:] += 0.25
            else:
                weight[center, center, 1, 1] += 1
            matrix = module.linear.weight[:, :, 0, 0].double()
            conv.weight.copy_(torch.einsum("oc,ckij->okij", matrix, weight))
            conv.bias.copy_(matrix @ spatial.bias.double() + module.linear.bias.double())
        return conv

    @torch.no_grad()
    def narrow_trunk(self, pretrained: bool) -> None:
        """Share indices across shortcuts and reconstruct each consumer's own missing activations."""
        assert TRUNK_BRANCH in ("both", "encoder", "decoder")
        if pretrained:
            data = torch.load(
                TRAINING_DATA_DIRECTORY / "ar10_gray_trunk_0133" / "maps.pt",
                map_location="cpu",
                weights_only=True,
            )
            assert (
                data["weights"]
                == "385f2e47bee090ec9f808ac88976d12107d02836f911b454bcb8997b55d856b3"
            )
            assert (
                data["source"] == "c8466f514eee027abff9c9ac12cd809a1932067fcd4ca5cb75f212a5ff7e85e0"
            )

        def kept(name: str, width: int) -> torch.Tensor:
            """[K] long indices shared by all equal-width skip connections in this branch."""
            assert width % TRUNK_DIVISOR == 0
            if pretrained:
                return data["groups"][name.split(".")[0] + str(width)][str(TRUNK_DIVISOR)][
                    "indices"
                ]
            return torch.arange(width // TRUNK_DIVISOR)

        def project(name: str, layer: nn.Conv2d, outputs: torch.Tensor | None = None) -> nn.Conv2d:
            """Fold a [C,K] linear lift of the retained inputs into a [D,C,h,w] convolution."""
            width = layer.in_channels
            channels = width // TRUNK_DIVISOR
            rows = outputs if outputs is not None else torch.arange(layer.out_channels)
            assert layer.groups == 1 and layer.padding_mode == "zeros"
            small = nn.Conv2d(
                channels, len(rows), layer.kernel_size, padding=layer.padding, stride=layer.stride
            )
            if pretrained:
                group = name.split(".")[0] + str(width)
                lift = data["groups"][group][str(TRUNK_DIVISOR)]["sites"][name]["lift"]
                assert lift.shape == (width, channels)
                small.weight.copy_(torch.einsum("ocij,ck->okij", layer.weight[rows], lift))
                small.bias.copy_(layer.bias[rows])
            return small

        for name, module in list(self.named_modules()):
            if TRUNK_BRANCH != "both" and not name.startswith(TRUNK_BRANCH + "."):
                continue
            if isinstance(module, ResnetBlock2D):
                inputs = kept(name, module.in_channels)
                outputs = kept(name, module.out_channels)
                self.select_affine(module.norm1, inputs)
                module.conv1 = project(name + ".conv1", module.conv1)
                module.conv2 = self.select_outputs(module.conv2, outputs)
                if module.in_channels != module.out_channels:
                    module.nin_shortcut = project(
                        name + ".nin_shortcut", module.nin_shortcut, outputs
                    )
                else:
                    assert torch.equal(inputs, outputs)
                module.in_channels = len(inputs)
                module.out_channels = len(outputs)
            elif isinstance(module, SpatialSelfAttention2D):
                indices = kept(name, module.q.in_channels)
                if pretrained:
                    attention = torch.load(
                        TRAINING_DATA_DIRECTORY / "ar10_gray_attention_0133" / "attention.pt",
                        weights_only=True,
                        map_location="cpu",
                    )
                    assert (
                        attention["weights"] == data["weights"]
                        and attention["source"] == data["source"]
                    )
                    mapping = attention["maps"][name.split(".")[0]][str(TRUNK_DIVISOR)]
                    assert torch.equal(mapping["indices"], indices)
                    lift = mapping["lift"]
                else:
                    lift = None
                self.narrow_attention(module, indices, lift)
            elif isinstance(module, (PXSDownsample, PXSUpsample)):
                spatial = self.fuse_resample(module, pretrained)
                projection = project(name, spatial, kept(name, spatial.out_channels))
                if isinstance(module, PXSUpsample):
                    self.set_submodule(
                        name, nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), projection)
                    )
                else:
                    self.set_submodule(name, projection)
        for key in ("encoder", "decoder"):
            if TRUNK_BRANCH not in ("both", key):
                continue
            branch = getattr(self, key)
            branch.conv_in = self.select_outputs(
                branch.conv_in, kept(key, branch.conv_in.out_channels)
            )
            self.select_affine(branch.norm_out, kept(key, branch.conv_out.in_channels))
            branch.conv_out = project(key + ".conv_out", branch.conv_out)

    @staticmethod
    def select_outputs(layer: nn.Conv2d, indices: torch.Tensor) -> nn.Conv2d:
        """Keep [K] long output indices of an ungrouped convolution, including its bias."""
        assert layer.groups == 1 and layer.stride == (1, 1)
        smaller = nn.Conv2d(
            layer.in_channels,
            len(indices),
            layer.kernel_size,
            padding=layer.padding,
            padding_mode=layer.padding_mode,
        )
        smaller.weight.copy_(layer.weight[indices])
        smaller.bias.copy_(layer.bias[indices])
        return smaller

    @torch.no_grad()
    def shrink(self, pretrained: bool) -> None:
        """Reduce the inner channels of selected residual blocks and fold the output regression."""
        assert REDUCE_IN in ("both", "encoder", "decoder")
        if SHRINK > 1:
            if pretrained:
                record = torch.load(
                    TRAINING_DATA_DIRECTORY / "ar10_gray_hidden_0133" / "blocks.pt",
                    map_location="cpu",
                    weights_only=True,
                )
                assert (
                    record["weights"]
                    == "385f2e47bee090ec9f808ac88976d12107d02836f911b454bcb8997b55d856b3"
                )
                assert (
                    record["source"]
                    == "c8466f514eee027abff9c9ac12cd809a1932067fcd4ca5cb75f212a5ff7e85e0"
                )
            for name, block in list(self.named_modules()):
                if not isinstance(block, ResnetBlock2D):
                    continue
                if REDUCE_IN != "both" and not name.startswith(REDUCE_IN + "."):
                    continue
                full = block.conv1.out_channels
                width = full // SHRINK
                assert width * SHRINK == full and width >= 16
                if pretrained:
                    selected = record["blocks"][name]["maps"][str(SHRINK)]
                    indices = selected["indices"]
                    lift = selected["lift"]
                else:
                    indices = torch.arange(width)
                    lift = None
                assert indices.numel() == width
                block.conv1 = self.select_outputs(block.conv1, indices)
                affine = block.norm2
                if isinstance(affine, DecoderSpatialNorm2D):
                    affine.conv_y = self.select_outputs(affine.conv_y, indices)
                    affine.conv_b = self.select_outputs(affine.conv_b, indices)
                    affine = affine.norm_layer
                assert isinstance(affine, ChannelAffine)
                affine.weight = nn.Parameter(affine.weight[indices])
                affine.bias = nn.Parameter(affine.bias[indices])
                layer = block.conv2
                result = nn.Conv2d(
                    width,
                    layer.out_channels,
                    layer.kernel_size,
                    padding=layer.padding,
                    padding_mode=layer.padding_mode,
                )
                if pretrained and REGRESS:
                    assert lift.shape == (full, width)
                    result.weight.copy_(torch.einsum("ocij,ck->okij", layer.weight, lift))
                else:
                    result.weight.copy_(layer.weight[:, indices])
                result.bias.copy_(layer.bias)
                block.conv2 = result
        if REDUCE_DEPTH:
            if REDUCE_IN in ("both", "encoder"):
                for level in self.encoder.down:
                    assert len(level.block) == 2
                    level.block = level.block[:1]
            if REDUCE_IN in ("both", "decoder"):
                for level in self.decoder.up:
                    assert len(level.block) == 3
                    level.block = level.block[: 3 - REDUCE_DEPTH]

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
