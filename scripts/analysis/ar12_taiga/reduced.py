"""Test the sensitivity of Taiga's dense predictor layers to E4M3 on training crops."""

import argparse
import json
import math
import sys
from collections import defaultdict

import torch
from torch import Tensor, nn
from torch.nn import functional

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, MODELS_DIRECTORY, REPOSITORY_ROOT
from stdev.pipelines.taiga.bridge import Bridge
from stdev.pipelines.taiga.float8 import MODES, PROJECTIONS, multiplier
from stdev.pipelines.taiga.transport import Transport

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts/analysis/ar12_taiga"))
from fit_schedule import _LPIPS, compare, load, pairs

FOLDER = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga" / "precision"


def rounded(x: Tensor, scale: float) -> Tensor:
    """Round BF16 [*,D] to E4M3 and back, at one fixed scale per activation or weight."""
    return x.mul(scale).clamp(-448, 448).to(torch.float8_e4m3fn).to(torch.bfloat16).div_(scale)


class Approximation(nn.Module):
    def __init__(self, layer: nn.Linear) -> None:
        super().__init__()
        self.layer = layer
        self.enabled = False
        self.calibrating = True
        self.maximum = 0.0
        self.scale = 1.0
        self.weight_scale = multiplier(layer.weight.abs().max().item())
        self.temporary = rounded(layer.weight, self.weight_scale)

    def fix(self) -> None:
        self.calibrating = False
        self.scale = multiplier(self.maximum)

    def forward(self, features: Tensor) -> Tensor:
        """BF16 [B,H,W,C] to [B,H,W,D], optionally round operands before the dense projection."""
        if self.calibrating:
            self.maximum = max(self.maximum, features.abs().max().item())
        if not self.enabled:
            return self.layer(features)
        return functional.linear(rounded(features, self.scale), self.temporary, self.layer.bias)


def instrumentation(model: Transport | Bridge) -> dict[tuple[int, str], Approximation]:
    layers = {}
    tower = model if isinstance(model, Bridge) else model.predictor
    for index, block in enumerate(tower.blocks):
        for key in PROJECTIONS:
            layer = Approximation(getattr(block, key))
            setattr(block, key, layer)
            layers[index, key] = layer
    return layers


def render(model: Transport | Bridge, full: Tensor, noise: Tensor) -> Tensor:
    """Native BF16 [B,C,H/s,W/s] and FP32 [B,32,48,48] scaled noise to signed [B,3,256,256]."""
    section = slice(320 // model.stride, 704 // model.stride)
    local = full[:, :, section, section].contiguous(memory_format=torch.channels_last)
    if isinstance(model, Bridge):
        grid = model.condition(full)[:, :, 20:44, 20:44].contiguous(
            memory_format=torch.channels_last
        )
        rgb = model.predict(local, grid, noise)
    else:
        grid = model.context(full)[:, :, 20:44, 20:44].contiguous(memory_format=torch.channels_last)
        base = model.base(full)[:, :, 40:88, 40:88].contiguous(memory_format=torch.channels_last)
        latent = model.sample(base, model.guidance(grid), noise)
        rgb = model.rgb(model.readout_inputs(local, latent))
    return rgb[:, :, 64:320, 64:320].float().clamp(-1, 1)


@torch.inference_mode()
def evaluate(number: int, start: int, count: int, seed: int, batch: int) -> None:
    if start + count + 4 > 629 or start < 0 or count < 2 or count % batch:
        raise ValueError((number, start, count))
    path = FOLDER / f"round_{number:04d}_{start}_{count}_{seed}.json"
    if path.is_file():
        raise FileExistsError(path)
    model = load(number, "model")
    layers = instrumentation(model)
    random = torch.Generator().manual_seed(seed)
    cpu = torch.device("cpu")
    distance = _LPIPS(net="vgg").eval().requires_grad_(False)
    for first in (start, start + 2):
        _, _, frames, _ = pairs(model.source, first, 2, cpu)
        render(model, frames, torch.randn(2, 32, 48, 48, generator=random) * model.noise)
    for layer in layers.values():
        layer.fix()
    measurements = defaultdict(list)
    for first in range(start + 4, start + count + 4, batch):
        truth, _, frames, _ = pairs(model.source, first, batch, cpu)
        noise = torch.randn(batch, 32, 48, 48, generator=random) * model.noise
        for label, names in MODES.items():
            for (_, name), layer in layers.items():
                layer.enabled = name in names
            pixels = render(model, frames, noise)
            if label == "reference":
                reference = pixels
            scores = compare(pixels, truth, distance)
            drift = (pixels - reference).mul(127.5).square().mean((1, 2, 3))
            measurements[label].append(torch.cat((scores, drift[:, None]), 1))
    summary = {}
    baseline = torch.cat(measurements["reference"]).double()
    for label, parts in measurements.items():
        values = torch.cat(parts).double()
        if not values.isfinite().all():
            raise ValueError(label)
        change = values - baseline
        row = dict(
            zip(
                ("psnr", "mae", "bias", "gradient", "lpips"),
                values[:, :5].mean(0).tolist(),
                strict=True,
            )
        )
        row.update(
            rms_to_baseline=values[:, 5].mean().sqrt().item(),
            psnr_delta=change[:, 0].mean().item(),
            lpips_delta=change[:, 4].mean().item(),
            psnr_se=change[:, 0].std().item() / math.sqrt(count),
        )
        summary[label] = row
        print(
            number,
            label,
            *(
                round(row[key], 5)
                for key in (
                    "psnr",
                    "lpips",
                    "gradient",
                    "rms_to_baseline",
                    "psnr_delta",
                    "lpips_delta",
                )
            ),
            flush=True,
        )
    FOLDER.mkdir(exist_ok=True, parents=True)
    scales = {
        f"{index}_{name}": (layer.scale, layer.weight_scale)
        for (index, name), layer in layers.items()
    }
    report = dict(
        number=number,
        source=model.source,
        start=start,
        count=count,
        batch=batch,
        seed=seed,
        calibration=4,
        results=summary,
        scales=scales,
    )
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("number", type=int)
    parser.add_argument("--start", type=int, default=576)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--threads", type=int, default=12)
    args = parser.parse_args()
    torch.hub.set_dir(str(MODELS_DIRECTORY / "torch/hub"))
    torch.set_num_threads(args.threads)
    evaluate(args.number, args.start, args.count, 14303, args.batch)
