"""Check transparent layer integrity on held-out Prism payloads, including a translated upscaling chain."""

import argparse
import json
import sys

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, BENCHMARK_DATA_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar13_recursive"))
from inputs import filename
from routes import FrozenAy, Translation, Upscale, checkpoint, initial_translator, initial_upscaler

INPUT = BENCHMARK_DATA_DIRECTORY / "prism_recursive_256"
OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar13_recursive/alpha"


def compare(pixels: Tensor, reference: Tensor) -> Tensor:
    """Return [B,6] opacity and composite sums from two straight [B,4,H,W] unit RGBA batches."""
    predicted = pixels.clamp(0, 1)
    opacity = reference[:, 3:]
    error = (predicted[:, 3:] - opacity).abs()
    edges = (
        functional.max_pool2d(opacity, 5, 1, 2) + functional.max_pool2d(-opacity, 5, 1, 2) > 0.05
    )
    scores = [error.mean((1, 2, 3)), (error * edges).sum((1, 2, 3)), edges.sum((1, 2, 3)).float()]
    for background in (0, 1):
        delta = (predicted[:, :3] - background) * predicted[:, 3:] - (
            reference[:, :3] - background
        ) * opacity
        scores.append(-10 * delta.square().mean((1, 2, 3)).clamp_min(1e-12).log10())
    scores.append(((predicted[:, 3:] - opacity) * (1 - edges.float())).abs().mean((1, 2, 3)))
    return torch.stack(scores, 1)


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cases",
        nargs="+",
        required=True,
        help="source:calls:size[:translator:upscaler:weights], with size 0 for 1x",
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--recursive", action="store_true", help="Add a second 2× pass from 128²")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    target = np.load(filename(INPUT, "rgba", 512), mmap_mode="r")
    decoder = FrozenAy()
    for spec in args.cases:
        source, calls, size, *extra = spec.split(":")
        if source not in ("ay", "ming", "qwen"):
            raise ValueError(source)
        t, u, weights = extra + ["-", "-", "ema"][len(extra) :]
        if args.recursive and size == "0":
            raise ValueError("A 4× evaluation needs an upscaler")
        suffix = "_4x" if args.recursive else ""
        side = 128 if args.recursive else 512 if size == "0" else 256
        path = OUTPUT / (spec.replace(":", "_") + suffix + ".json")
        if path.exists() and not args.smoke:
            continue
        inputs = np.load(filename(INPUT, source + "_rgba", side), mmap_mode="r")
        if len(inputs) != len(target) or len(inputs) != 256:
            raise ValueError(spec)
        translator = upscaler = None
        if source != "ay":
            original = (
                initial_translator(source, int(calls))
                if t == "-"
                else checkpoint(int(t), "translator", weights)
            )
            translator = Translation(original)
            assert translator.rgba and translator.calls == int(calls)
        if size != "0":
            original = (
                initial_upscaler(int(size)) if u == "-" else checkpoint(int(u), "upscaler", weights)
            )
            upscaler = Upscale(original)
        draws = torch.Generator(device="cuda").manual_seed(917)
        texture = torch.Generator(device="cuda").manual_seed(7081)
        initial = torch.Generator(device="cuda").manual_seed(107081)
        values = []
        for first in range(0, 8 if args.smoke else len(target), 4):
            means = torch.tensor(inputs[first : first + 4], device="cuda").float()
            reference = (
                torch.tensor(target[first : first + 4], device="cuda").permute(0, 3, 1, 2).float()
                / 255
            )
            with torch.autocast("cuda", torch.bfloat16):
                if translator is not None:
                    n = side // 8
                    noise = torch.randn(4, 48, n, n, device="cuda", generator=draws)
                    noise[:, 32:] = 0
                    means = translator(means, noise)
                if args.recursive:
                    noise = torch.randn(4, 48, 32, 32, device="cuda", generator=initial)
                    means = upscaler(means, noise)
                if upscaler is not None:
                    noise = torch.randn(4, 48, 64, 64, device="cuda", generator=texture)
                    means = upscaler(means, noise)
            pixels = decoder(means, alpha=True).add(1).mul(0.5)
            values.append(compare(pixels, reference).cpu())
        metrics = torch.cat(values).double()
        if not metrics.isfinite().all():
            raise ValueError(spec)
        summary = dict(
            case=spec,
            factor=512 // side,
            count=len(metrics),
            alpha_mae=metrics[:, 0].mean().item(),
            edge_mae=(metrics[:, 1].sum() / metrics[:, 2].sum()).item(),
            composite_db=metrics[:, 3:5].mean().item(),
            interior_mae=metrics[:, 5].mean().item(),
        )
        print(json.dumps(summary), flush=True)
        if not args.smoke:
            path.write_text(json.dumps(summary, indent=2) + "\n")
        del translator, upscaler


if __name__ == "__main__":
    main()
