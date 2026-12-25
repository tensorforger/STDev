"""One benchmark for translation, chained enlargement, recursive enlargement and restoration."""

import argparse
import fcntl
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors.torch import save_file
from torch import Tensor

from stdev.benchmark.image_quality import (
    FID_PATCH_SIZE,
    ImageBenchmarkSet,
    build_fid_evaluator,
    save_image,
)
from stdev.benchmark.run_files import load_run
from stdev.paths import (
    ANALYSIS_OUTPUTS_DIRECTORY,
    BENCHMARK_CACHE_DIRECTORY,
    MODELS_DIRECTORY,
    REPOSITORY_ROOT,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inputs import ALL, AXIS, HOLDOUT, filename
from interface import Plan
from routes import FrozenAy, Translation, Upscale, checkpoint, initial_translator, initial_upscaler

sys.path.insert(0, str(REPOSITORY_ROOT / "scripts/analysis/ar12_taiga"))
from confirm import texture, texture_summary, timing, write
from full_reference import build, measure

OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar13_recursive"
SAMPLES = (0, 18, 107, 203, 323, 484, 500, 641, 713, 805, 902, 995)


@dataclass(frozen=True)
class Route:
    """A path through the same production models for all benchmark rows."""

    source: str
    factor: int
    calls: int = 1
    size: int = 100
    translator: int | None = None
    upscaler: int | None = None
    variant: str = ""
    seed: int = 917
    weights: str = "ema"

    def __post_init__(self) -> None:
        if self.source not in ALL or self.factor not in (1, 2, 4):
            raise ValueError(self)
        if self.source == "ay" and self.factor == 1:
            raise ValueError(self)

    @property
    def key(self) -> str:
        t = (
            ""
            if self.source == "ay"
            else f"_t{self.calls}-{self.translator if self.translator is not None else 'stock'}"
        )
        u = (
            ""
            if self.factor == 1
            else f"_u{self.size}-{self.upscaler if self.upscaler is not None else 'stock'}"
        )
        label = "" if self.weights == "ema" else "_" + self.weights
        return f"{self.source}_{self.factor}x{self.variant}{t}{u}{label}_s{self.seed}"

    def inputs(self, dataset: Path, count: int) -> Tensor:
        """Native CPU codes [N,C,h,w] for the fixed sample prefix, no transformations."""
        path = filename(dataset, self.source, 1024 // self.factor, self.variant)
        values = torch.from_numpy(np.load(path, mmap_mode="c")[:count])
        if len(values) != count:
            raise ValueError(path)
        return values


class Renderer:
    """Use a shared decoder, paired random starts and exactly one translation per whole chain."""

    def __init__(self, route: Route, decoder: FrozenAy) -> None:
        self.route = route
        self.decoder = decoder
        self.translation = None
        self.upscale = None
        if route.source != "ay":
            path = (
                initial_translator(route.source, route.calls)
                if route.translator is None
                else checkpoint(route.translator, "translator", route.weights)
            )
            self.translation = Translation(path)
            if self.translation.calls != route.calls:
                raise ValueError(path)
        if route.factor > 1:
            path = (
                initial_upscaler(route.size)
                if route.upscaler is None
                else checkpoint(route.upscaler, "upscaler", route.weights)
            )
            self.upscale = Upscale(path)
        self.reset()

    def reset(self) -> None:
        self.index = 0
        self.random = torch.Generator(device="cuda").manual_seed(self.route.seed)

    def noise(self, batch: int, side: int, level: int) -> Tensor:
        """Independent, indexed Gaussian RGB and alpha starts [B,48,h,w] at each level."""
        samples = []
        generator = torch.Generator(device="cuda")
        for index in range(self.index, self.index + batch):
            generator.manual_seed(index + level * 100000 + 1000 * (self.route.seed - 917))
            samples.append(
                torch.cat(
                    [
                        torch.randn(1, c, side, side, device="cuda", generator=generator)
                        for c in (32, 16)
                    ],
                    1,
                )
            )
        return torch.cat(samples)

    @torch.inference_mode()
    def raw(self, codes: Tensor) -> Tensor:
        """Packed source [B,C,h,w] to raw RGB(A) [B,32 or 48,H,W] after the full chain."""
        with torch.autocast("cuda", torch.bfloat16):
            batch = len(codes)
            side = 128 // self.route.factor
            if self.translation is not None:
                channels = 48 if self.translation.rgba else 32
                if self.route.factor == 1:
                    noise = torch.randn(
                        batch, channels, side, side, generator=self.random, device="cuda"
                    )
                else:
                    generator = torch.Generator(device="cuda").manual_seed(self.route.seed)
                    sample = torch.randn(
                        1, channels, side, side, generator=generator, device="cuda"
                    )
                    noise = sample.expand(batch, -1, -1, -1).contiguous()
                noise[:, 32:] = 0
                result = torch.cat(
                    [
                        self.translation(x.float(), n)
                        for x, n in zip(codes.split(4), noise.split(4), strict=True)
                    ]
                )
            else:
                result = codes.float()
            if self.upscale is not None:
                result = self.decoder.complete(result)
                for level in range(1 if self.route.factor == 2 else 2):
                    side *= 2
                    noise = self.noise(batch, side, level)
                    chunk = 2 if self.route.size == 500 and side >= 128 else 4
                    result = torch.cat(
                        [
                            self.upscale(x, n)
                            for x, n in zip(result.split(chunk), noise.split(chunk), strict=True)
                        ]
                    )
            self.index += batch
            return result

    @torch.inference_mode()
    def __call__(self, codes: Tensor) -> Tensor:
        """Native [B,C,h,w] codes to unclipped unit RGB [B,3,1024,1024]."""
        raw = self.raw(codes)
        return torch.cat([self.decoder(x) for x in raw.split(2)]).add_(1).mul_(0.5)


class Suite:
    """Accumulate the canonical patch and image FIDs from byte-rounded predictions."""

    def __init__(self, dataset: Path, count: int, smoke: bool = False) -> None:
        self.dataset = dataset
        self.count = 8 if smoke else count
        self.smoke = smoke
        self.truth = torch.from_numpy(np.load(dataset / "rgb.npy", mmap_mode="c")[: self.count])
        self.decoder = FrozenAy()
        if smoke:
            return
        ref = dataset.parent / "axis_v1_1k_taiga" if dataset == AXIS else dataset
        benchmark = ImageBenchmarkSet(ref, (), count)
        folder = BENCHMARK_CACHE_DIRECTORY / ref.name
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / f"ar13_{count}.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.metric = build_fid_evaluator(benchmark, folder, 1024)
        self.lpips = build(torch.device("cuda"))

    @torch.inference_mode()
    def run(
        self, route: Route, folder: Path, features: bool = False, samples: bool = False
    ) -> dict:
        dest = folder / f"{route.key}.json"
        if dest.exists() and not self.smoke:
            previous = json.loads(dest.read_text())
            if previous["count"] != self.count or previous["dataset"] != self.dataset.name:
                raise ValueError(dest)
            return previous
        folder.mkdir(parents=True, exist_ok=True)
        renderer = Renderer(route, self.decoder)
        codes = route.inputs(self.dataset, self.count)
        times = timing(renderer, codes, self.smoke)
        renderer.reset()
        if self.smoke:
            result = renderer(codes.cuda())
            if not result.isfinite().all() or result.shape != (self.count, 3, 1024, 1024):
                raise ValueError(result.shape)
            print("render smoke", route.key, times["latency_ms"], flush=True)
            return times
        rows = []
        saved = []
        handle = None
        if features:

            def record(
                module: torch.nn.Module, arguments: tuple[Tensor, ...], output: Tensor
            ) -> None:
                """Collect per-image [B,16,2048] ordered patch features."""
                saved.append(output.detach().float().cpu().reshape(-1, 16, 2048))

            handle = self.metric.metrics[FID_PATCH_SIZE].inception.register_forward_hook(record)
        begin = time.monotonic()
        try:
            for start in range(0, len(codes), 8):
                prediction = renderer(codes[start : start + 8].cuda())
                if not prediction.isfinite().all() or prediction.shape != (8, 3, 1024, 1024):
                    raise ValueError((route, start))
                image = prediction.clamp(0, 1).mul(255).round().div(255)
                truth = self.truth[start : start + 8].cuda().permute(0, 3, 1, 2).float() / 255
                error = image - truth
                row = dict(
                    psnr=-10 * error.double().square().mean((1, 2, 3)).clamp_min(1e-12).log10(),
                    rgb_mae=error.abs().mean((1, 2, 3)) * 255,
                    color_bias=error.mean((2, 3)).abs().mean(1) * 255,
                    **measure(image, truth, self.lpips),
                    **texture(image, truth),
                )
                rows.append({k: v.cpu() for k, v in row.items()})
                self.metric.update(image)
                if samples:
                    for i in SAMPLES:
                        if start <= i < start + 8:
                            save_image(image[i - start], folder / route.key / f"{i:04d}.png")
            scores = self.metric.compute()
        finally:
            if handle:
                handle.remove()
        arrays = {k: torch.cat([r[k] for r in rows]) for k in rows[0]}
        scores.update({k: v.double().mean().item() for k, v in arrays.items() if v.ndim == 1})
        scores.update(texture_summary(arrays))
        if not all(math.isfinite(v) for v in scores.values()):
            raise FloatingPointError(scores)
        if features:
            arrays["features"] = torch.cat(saved)
            if arrays["features"].shape != (self.count, 16, 2048):
                raise ValueError(route)
        save_file({k: v.contiguous() for k, v in arrays.items()}, dest.with_suffix(".safetensors"))
        result = dict(
            route=asdict(route),
            dataset=self.dataset.name,
            count=self.count,
            seconds=time.monotonic() - begin,
            **scores,
            **times,
        )
        write(dest, result)
        print(
            route.key,
            {
                k: round(result[k], 5)
                for k in ("patch_fid", "fid", "alex_lpips", "psnr", "latency_ms", "seconds")
            },
            flush=True,
        )
        return result


def routes(plan: Plan, smoke: bool, weights: str = "ema") -> list[Route]:
    tests = plan.tests or (f"{plan.source}:2",)
    result = []
    for item in tests:
        source, factor, *variant = item.split(":")
        translation = plan.number if plan.train_translation else plan.translator
        upscaler = plan.number if plan.train_upscale else plan.upscaler
        result.append(
            Route(
                source,
                int(factor),
                plan.calls,
                plan.size,
                None if smoke or source == "ay" else translation,
                None if smoke or factor == "1" else upscaler,
                "_" + variant[0] if variant else "",
                weights=weights,
            )
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--count", type=int, choices=[192, 1000])
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--features", action="store_true")
    parser.add_argument("--samples", action="store_true")
    parser.add_argument(
        "--routes",
        nargs="+",
        help="source:factor:calls:size[:translator:upscaler:variant:seed:weights]",
    )
    parser.add_argument("--folder")
    args = parser.parse_args()
    torch.hub.set_dir(str(MODELS_DIRECTORY / "torch" / "hub"))
    cv2.setNumThreads(1)
    dataset = HOLDOUT if args.holdout else AXIS
    if args.run:
        plan = load_run(args.run).plan
        cases = routes(plan, args.smoke)
        if args.smoke:
            cases = [max(cases, key=lambda r: r.factor)]
        count = args.count or plan.count
        folder = plan.output(args.smoke) / "benchmark"
    else:
        count = args.count or 1000
        folder = OUTPUT / (args.folder or "references") / dataset.name / str(count)
        cases = []
        for test in args.routes:
            source, factor, calls, size, *extra = test.split(":")
            defaults = ["-", "-", "", "917", "ema"]
            t, u, variant, seed, weights = extra + defaults[len(extra) :]
            cases.append(
                Route(
                    source,
                    int(factor),
                    int(calls),
                    int(size),
                    int(t) if t != "-" else None,
                    int(u) if u != "-" else None,
                    variant,
                    int(seed),
                    weights,
                )
            )
    suite = Suite(dataset, count, args.smoke)
    values = [suite.run(case, folder, args.features, args.samples) for case in cases]
    if args.run and not args.smoke:
        write(folder / "metrics.json", {"count": count, "results": values})


if __name__ == "__main__":
    main()
