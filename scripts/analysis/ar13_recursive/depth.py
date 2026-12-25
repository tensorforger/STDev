"""Additional 8× and 16× supervised tests, with an exact 4× renderer parity check."""

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import torch
from safetensors.torch import save_file
from torch import Tensor
from torch.nn import functional

from stdev.paths import MODELS_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(RESEARCH_DIRECTORY / "ar13_recursive"))
from evaluate import (
    AXIS,
    FID_PATCH_SIZE,
    HOLDOUT,
    OUTPUT,
    SAMPLES,
    Renderer,
    Route,
    Suite,
    measure,
    save_image,
    texture,
    texture_summary,
    timing,
    write,
)
from inputs import ANCHORS


@dataclass(frozen=True)
class Chain(Route):
    """Fixed native posterior mean followed by a translation and repeated doubling."""

    def __post_init__(self) -> None:
        if (
            self.source not in ANCHORS
            or self.factor not in (4, 8, 16)
            or self.variant
            or self.calls not in (1, 4)
            or self.size not in (20, 100, 500)
            or self.weights not in ("ema", "raw", "middle", "early")
        ):
            raise ValueError(self)


def parse(spec: str) -> Chain:
    """Use the AR13 comma-free route syntax with optional checkpoint and weight selection."""
    name, factor, calls, size, *extra = spec.split(":")
    first, second, variant, seed, weights = extra + ["-", "-", "", "917", "ema"][len(extra) :]
    return Chain(
        name,
        int(factor),
        int(calls),
        int(size),
        None if first == "-" else int(first),
        None if second == "-" else int(second),
        variant,
        int(seed),
        weights,
    )


class RecursiveRenderer(Renderer):
    """Match AR13 CUDA noise, batch splits, raw opacity and decoder for further passes."""

    @torch.inference_mode()
    def raw(self, codes: Tensor) -> Tensor:
        """Native BCHW posterior means at 1024/f to the final [B,48,128,128] raw Ay output."""
        batch = len(codes)
        side = 128 // self.route.factor
        state = codes.float()
        with torch.autocast("cuda", torch.bfloat16):
            if self.translation is not None:
                generator = torch.Generator(device="cuda").manual_seed(self.route.seed)
                channels = 48 if self.translation.rgba else 32
                seed = torch.randn(1, channels, side, side, generator=generator, device="cuda")
                seed[:, 32:] = 0
                state = torch.cat(
                    [
                        self.translation(chunk, seed.expand(len(chunk), -1, -1, -1).contiguous())
                        for chunk in state.split(4)
                    ]
                )
            state = self.decoder.complete(state)
            for level in range(self.route.factor.bit_length() - 1):
                side *= 2
                noise = self.noise(batch, side, level)
                chunk = 2 if self.route.size == 500 and side >= 128 else 4
                state = torch.cat(
                    [
                        self.upscale(x, n)
                        for x, n in zip(state.split(chunk), noise.split(chunk), strict=True)
                    ]
                )
        self.index += batch
        return state


@torch.inference_mode()
def score(suite: Suite, chain: Chain, folder: Path, features: bool, samples: bool) -> None:
    """Score known targets and measure color error at the scale of the observation."""
    dest = folder / f"{chain.key}.json"
    if dest.exists() and not suite.smoke:
        record = json.loads(dest.read_text())
        if (
            record["count"] != suite.count
            or record["dataset"] != suite.dataset.name
            or record["route"] != asdict(chain)
            or (features and not record["features"])
            or (samples and not record["samples"])
        ):
            raise FileExistsError(dest)
        return
    renderer = RecursiveRenderer(chain, suite.decoder)
    codes = chain.inputs(suite.dataset, suite.count)
    perf = timing(renderer, codes, suite.smoke)
    renderer.reset()
    if suite.smoke or chain.factor == 4:
        inputs = codes[:8].cuda()
        result = renderer(inputs)
        if result.shape != (8, 3, 1024, 1024) or not torch.isfinite(result).all():
            raise ValueError(chain)
        if chain.factor == 4:
            renderer.reset()
            expected = Renderer.raw(renderer, inputs)
            renderer.reset()
            torch.testing.assert_close(expected, renderer.raw(inputs), atol=0, rtol=0)
            print("Exact match to AR13 4× renderer", chain.key, flush=True)
        if suite.smoke:
            print("Smoke passed", chain.key, perf["latency_ms"], flush=True)
            return
        renderer.reset()
    folder.mkdir(parents=True, exist_ok=True)
    values = []
    embeddings = []

    def collect(module: torch.nn.Module, inputs: tuple[Tensor, ...], output: Tensor) -> None:
        """Record [16*B,2048] Inception activations in image order."""
        embeddings.append(output.detach().float().cpu().reshape(-1, 16, 2048))

    hook = None
    if features:
        hook = suite.metric.metrics[FID_PATCH_SIZE].inception.register_forward_hook(collect)
    start = time.monotonic()
    try:
        for row in range(0, suite.count, 8):
            prediction = renderer(codes[row : row + 8].cuda())
            if prediction.shape != (8, 3, 1024, 1024) or not torch.isfinite(prediction).all():
                raise ValueError((chain, row))
            image = prediction.clamp(0, 1).mul(255).round().div(255)
            target = suite.truth[row : row + 8].cuda().permute(0, 3, 1, 2).float() / 255
            error = image - target
            coarse = functional.avg_pool2d(error, chain.factor)
            metrics = dict(
                psnr=-10 * error.double().square().mean((1, 2, 3)).clamp_min(1e-12).log10(),
                coarse_rms=coarse.square().mean((1, 2, 3)).sqrt() * 255,
                color_bias=error.mean((2, 3)).abs().mean(1) * 255,
                rgb_mae=error.abs().mean((1, 2, 3)) * 255,
                **measure(image, target, suite.lpips),
                **texture(image, target),
            )
            values.append({name: value.cpu() for name, value in metrics.items()})
            suite.metric.update(image)
            if samples:
                for index in SAMPLES:
                    if row <= index < row + 8:
                        save_image(image[index - row], folder / chain.key / f"{index:04d}.png")
        scores = suite.metric.compute()
    finally:
        if hook is not None:
            hook.remove()
    arrays = {key: torch.cat([v[key] for v in values]) for key in values[0]}
    scores.update({k: v.double().mean().item() for k, v in arrays.items() if v.ndim == 1})
    scores.update(texture_summary(arrays))
    if not all(math.isfinite(v) for v in scores.values()):
        raise FloatingPointError(chain)
    if features:
        arrays["features"] = torch.cat(embeddings)
        if arrays["features"].shape != (suite.count, 16, 2048):
            raise ValueError(chain)
    save_file({k: v.contiguous() for k, v in arrays.items()}, dest.with_suffix(".safetensors"))
    write(
        dest,
        dict(
            dataset=suite.dataset.name,
            route=asdict(chain),
            count=suite.count,
            samples=samples,
            features=features,
            seconds=time.monotonic() - start,
            **perf,
            **scores,
        ),
    )
    print(
        chain.key,
        {k: round(scores[k], 5) for k in ("patch_fid", "psnr", "alex_lpips", "coarse_rms")},
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--routes", required=True, nargs="+")
    parser.add_argument("--count", type=int, choices=(192, 1000), default=192)
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--features", action="store_true")
    parser.add_argument("--samples", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.hub.set_dir(str(MODELS_DIRECTORY / "torch" / "hub"))
    suite = Suite(HOLDOUT if args.holdout else AXIS, args.count, args.smoke)
    folder = OUTPUT / "depth" / suite.dataset.name / str(args.count)
    for spec in args.routes:
        score(suite, parse(spec), folder, args.features, args.samples)


if __name__ == "__main__":
    main()
