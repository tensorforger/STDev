"""Distributed AR10 native-layer scoring with the original render and metric functions."""

import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as distributed
from torch import nn
from torchmetrics.functional.image.lpips import _LPIPS

from stdev.paths import RESEARCH_DIRECTORY
from stdev.pipelines.vae.engine import aggregate, rank, world
from stdev.pipelines.vae.layers import TEST_PIXELS
from stdev.pipelines.vae.selection import write_json

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar10_rgba"))
import transparent


@torch.no_grad()
def native(
    model: nn.Module, directory: Path, label: str, step: int, *, oracle: bool = False
) -> dict[str, float]:
    """Score 1,024 held-out native subjects, two views each, over four fixed backgrounds."""
    started = time.monotonic()
    if rank() == 0:
        transparent.prepare()
    if world() > 1:
        distributed.barrier()
    pixels, _ = transparent.data()
    axis = np.load(transparent.AXIS, mmap_mode="r")
    count, batch = 2 * transparent.COUNT, transparent.BATCH
    extractor = transparent.network("cuda")
    perceptual = _LPIPS(net="alex").eval().cuda()
    features = torch.zeros(count, 4, 2048, device="cuda")
    visits = torch.zeros(count, dtype=torch.int32, device="cuda")
    metrics = {}
    for start in range(batch * rank(), count, batch * world()):
        indices = np.arange(start, start + batch)
        source = transparent.to_device(pixels[indices])
        output = model.decode(model.encode(source)).float()
        result = output.clamp(0, 1).mul(255).round().div(255)
        if oracle:
            result[:, 3:] = source[:, 3:]
        canvas = transparent.background(indices, axis)
        color, activations = transparent.color_metrics(
            source, result, canvas, perceptual, extractor
        )
        alpha = transparent.alpha_metrics(source, result)
        for key, values in {**alpha, **color}.items():
            if key not in metrics:
                metrics[key] = torch.zeros(count, device="cuda")
            metrics[key][start : start + batch] = values
        visits[start : start + batch] += 1
        features[start : start + batch] = activations
    features = aggregate(features)
    if not (aggregate(visits) == 1).all() or not features.isfinite().all():
        raise ValueError("Invalid native layer evaluation")
    values = aggregate(torch.stack(list(metrics.values()))).cpu()
    per_view = dict(zip(metrics, values, strict=True))
    scores = transparent.reduce_metrics(per_view, np.arange(transparent.COUNT))
    primary = torch.zeros((), dtype=torch.float64, device="cuda")
    if rank() == 0:
        real = torch.load(transparent.FEATURES, weights_only=True, map_location="cpu")
        if real["sha256"] != TEST_PIXELS:
            raise ValueError("Different AR10 layer reference")
        primary.fill_(transparent.fid(real["features"], features.cpu()))
    if world() > 1:
        distributed.broadcast(primary, 0)
    scores["composite_patch_fid"] = float(primary)
    if not all(map(math.isfinite, scores.values())):
        raise FloatingPointError(scores)
    if rank() == 0:
        directory.mkdir(parents=True, exist_ok=True)
        record = dict(
            settings=dict(
                benchmark="rgba_layers_v1",
                weights=label,
                step=step,
                dtype="bfloat16",
                foregrounds=transparent.COUNT,
                views=2,
                backgrounds=transparent.BACKGROUNDS,
                num_samples=count * 4,
                sampler="posterior mean",
                hff=None,
                oracle=oracle,
            ),
            quality=scores,
            seconds=time.monotonic() - started,
        )
        write_json(directory / "metrics.json", record)
        np.savez(
            directory / "per_foreground.npz",
            **{key: tensor.numpy().reshape(-1, 2) for key, tensor in per_view.items()},
        )
        print("Native", label, step, scores, "seconds", record["seconds"], flush=True)
    return scores


@torch.no_grad()
def opaque_control(alpha: nn.Module) -> dict[str, float]:
    """Evaluate the constant opaque input shared by all 1,000 full-resolution Axis photos."""
    original = torch.ones(4, 1, 1024, 1024, device="cuda")
    opacity = alpha.decode(alpha.encode(original))
    residual = 1 - opacity
    return dict(
        axis_opacity_mae=residual.mean().item(),
        axis_opacity_max=residual.amax().item(),
        axis_nonopaque_bytes=(opacity.mul(255).round() != 255).float().mean().item(),
    )


class Opaque(nn.Module):
    """Run a joint decoder with the true full-frame code of an all-opaque mask."""

    def __init__(self, codec: nn.Module) -> None:
        super().__init__()
        self.codec = codec
        self.opaque_codes: torch.Tensor | None = None
        self.values: list[torch.Tensor] = []

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        """Axis RGB [4,3,1024,1024] in [0,1] to raw [4,48,1,128,128] means."""
        self.original = pixels
        if self.opaque_codes is None:
            self.opaque_codes = self.codec.encode_alpha(torch.ones_like(pixels[:, :1]))
        return torch.cat((self.codec.encode_rgb(pixels), self.opaque_codes), dim=1)

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Raw [4,48,1,128,128] to unclipped RGB [4,3,1024,1024] in [0,1] units."""
        result = self.codec.decode(latents)
        quantized = result.clamp(0, 1).mul(255).round().div(255)
        alpha = quantized[:, 3:]
        leak = 1 - result[:, 3:]
        fields = [
            leak.mean((1, 2, 3)),
            leak.amax((1, 2, 3)),
            (alpha != 1).float().mean((1, 2, 3)),
            (alpha < 0.99).float().mean((1, 2, 3)),
        ]
        for background in (0.0, 1.0):
            render = (quantized[:, :3] * alpha + background * (1 - alpha)).mul(255).round().div(255)
            error = (render - self.original).square().mean((1, 2, 3))
            fields.append(-10 * error.clamp_min(1e-12).log10())
        self.values.append(torch.stack(fields, 1))
        return result[:, :3]

    def summary(self) -> dict[str, float]:
        values = torch.cat(self.values)
        means = aggregate(values.double().sum(0)) / 1000
        maximum = aggregate(values[:, 1].amax(), distributed.ReduceOp.MAX)
        return dict(
            axis_opacity_mae=means[0].item(),
            axis_opacity_max=maximum.item(),
            axis_nonopaque_bytes=means[2].item(),
            axis_alpha_below_99pct=means[3].item(),
            axis_black_psnr=means[4].item(),
            axis_white_psnr=means[5].item(),
        )


@torch.no_grad()
def evaluate_paired(
    network: nn.Module, config: dict, directory: Path, label: str, step: int
) -> dict[str, float]:
    """Full RGB Axis and native RGBA scores for a frozen parent and an evolving branch."""
    from stdev.pipelines.vae.alpha import AlphaCodec, TeacherPair
    from stdev.pipelines.vae.decoder import JointCodec
    from stdev.pipelines.vae.evaluation import axis
    from stdev.pipelines.vae.selection import load_state, rgb_model, selection

    started = time.monotonic()
    rgb = selection(config["rgb_run"])
    if rgb["sha256"] != config["rgb_sha256"]:
        raise ValueError("RGB parent changed during training")
    color = rgb_model(rgb).to(
        device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last
    )
    if config["stage"] == "alpha":
        pair = TeacherPair(color, network).eval().requires_grad_(False)
        scores = native(pair, directory / "native", label, step)
        scores.update(opaque_control(network))
        color_scores = axis(color, directory / "axis", rgb["weights"], rgb["step"])
        if (
            rgb.get("metric") == "patch_fid"
            and abs(color_scores["patch_fid"] - rgb["score"]) > 1e-5
        ):
            raise ValueError("Frozen RGB benchmark changed")
        scores.update(color_scores)
    elif config["stage"] == "joint":
        alpha = selection(config["alpha_run"])
        if (
            alpha["sha256"] != config["alpha_sha256"]
            or alpha["model_config"]["rgb_sha256"] != rgb["sha256"]
        ):
            raise ValueError("Opacity parent changed during training")
        opacity = AlphaCodec()
        opacity.load_state_dict(load_state(alpha), strict=True)
        pair = JointCodec(color.encoder, opacity.encoder, network).eval().requires_grad_(False)
        pair.to(device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last)
        del color, opacity
        scores = native(pair, directory / "native", label, step)
        wrapper = Opaque(pair)
        scores.update(axis(wrapper, directory / "axis", label, step))
        scores.update(wrapper.summary())
        scores["joint_score"] = math.sqrt(scores["patch_fid"] * scores["composite_patch_fid"])
        if rank() == 0:
            print(
                "Joint",
                label,
                step,
                scores["joint_score"],
                "opacity MAE",
                scores["axis_opacity_mae"],
                flush=True,
            )
    else:
        raise ValueError(config["stage"])
    if rank() == 0:
        write_json(
            directory / "metrics.json",
            dict(
                settings=dict(
                    benchmark=["axis_v1_1k_flux2_2x", "rgba_layers_v1"],
                    weights=label,
                    step=step,
                    dtype="bfloat16",
                    sampler="posterior mean",
                    hff=None,
                    rgb_run=rgb["run"],
                    rgb_sha256=rgb["sha256"],
                    alpha_sha256=config.get("alpha_sha256"),
                ),
                quality=scores,
                seconds=time.monotonic() - started,
            ),
        )
    return scores
