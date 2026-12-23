"""Measure the 2.0 release files with the ComfyUI-Steppe standalone API.

Use the 512/1024 RGB pairs of the existing Axis v1 benchmark. Only the pixel files are
shared with the FLUX.2 benchmark. All methods here start from the same AyVAE encoding.
Run quality and timings separately so timing can have exclusive use of the GPU.
"""

import argparse
import gc
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import torch
from spandrel import ImageModelDescriptor, ModelLoader

from stdev.benchmark.image_quality import ImageBenchmarkSet, build_fid_evaluator, evaluate_quality
from stdev.paths import (
    BENCHMARK_CACHE_DIRECTORY,
    BENCHMARK_DATA_DIRECTORY,
    BENCHMARK_OUTPUTS_DIRECTORY,
    MODELS_DIRECTORY,
    REPOSITORY_ROOT,
)

sys.path.insert(0, str(REPOSITORY_ROOT.parent / "ComfyUI-Steppe"))

from steppe import (
    AyVAE,
    TranslateSettings,
    UpscaleSettings,
    load_ayvae,
    load_translator_file,
    load_upscaler_file,
)
from steppe.catalog import AYVAE_SOURCES

DATASET = "axis_v1_1k_flux2_2x"
OUTPUT = BENCHMARK_OUTPUTS_DIRECTORY / "steppe2_release_axis"
BASELINES = {
    "bicubic": None,
    "span": MODELS_DIRECTORY / "2xNomosUni_span_multijpg/2xNomosUni_span_multijpg.safetensors",
    "esrgan": MODELS_DIRECTORY / "RealESRGAN_x2plus.pth",
}
UPSCALERS = ["20M_1step", "100M_1step", "500M_1step", "500M_base"]
EFFORTS = ["low", "medium", "high"]


def time_predictions(predict: Callable[[int], torch.Tensor], output: Path, smoke: bool) -> None:
    """Time one prediction per synchronized call. The output is RGB or a translated latent."""
    for index in range(1 if smoke else 10):
        predict(index)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    timings = []
    for index in range(1 if smoke else 60):
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = predict(index)
        torch.cuda.synchronize()
        timings.append(1000 * (time.perf_counter() - start))
        assert torch.isfinite(result).all()
        del result
    report = dict(
        samples=len(timings),
        mean=np.mean(timings),
        median=np.median(timings),
        p95=np.percentile(timings, 95),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        ms=timings,
    )
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(output.stem, "ms", round(report["median"], 3), flush=True)


def translator_timings(weights: Path, output: Path, smoke: bool) -> None:
    """Benchmark CPU-to-CPU translation of a seeded, synthetic 1024² source, excluding VAE calls."""
    for source, folder, prefix, _ in AYVAE_SOURCES:
        for variant in ["1step", "base"]:
            destination = output / f"translate_{prefix}_{variant}_time.json"
            if destination.exists():
                continue
            path = (
                weights
                / f"Steppe-{folder}-to-AyVAE-2D"
                / f"steppe_{prefix}_to_ayvae_2d_100M_{variant}.safetensors"
            )
            translator = load_translator_file(str(path))
            assert translator.source_space.name == source
            translator.model.cuda()
            side = 64 if source in ("qwen_image_2_1", "h3_image", "flux_2", "dinac3_96") else 128
            latent = torch.randn(
                (1, translator.source_space.channels, side, side),
                generator=torch.Generator().manual_seed(917),
            )

            def predict(index: int) -> torch.Tensor:
                """Return a float32 AyVAE latent [1,48,128,128] on CPU."""
                return translator.translate(latent, TranslateSettings(seed=index))

            assert predict(0).shape == (1, 48, 128, 128)
            time_predictions(predict, destination, smoke)
            translator = None


def input_codes(data: ImageBenchmarkSet, codec: AyVAE, output: Path) -> torch.Tensor:
    """Return opaque AyVAE latents [N,48,64,64] encoded once, cached on CPU."""
    path = output / "low.pt"
    if not path.exists():
        codes = []
        for start in range(0, len(data), 8):
            low = data.load_pixels(
                data.low_resolution_directory, data.sample_names[start : start + 8]
            )
            codes.append(codec.encode(low).cpu())
        torch.save(torch.cat(codes), path)
    low = torch.load(path, map_location="cpu", weights_only=True)
    assert low.shape == (len(data), 48, 64, 64)
    return low


def benchmark(arguments: argparse.Namespace, output: Path) -> None:
    """Score the same output latents at every decoder effort. Timing always runs the entire path."""
    data = ImageBenchmarkSet(BENCHMARK_DATA_DIRECTORY / DATASET, (), 8 if arguments.smoke else 1000)
    codec = load_ayvae(str(arguments.weights / "AyVAE-2D/ayvae_2d.safetensors"), device="cuda")
    low = input_codes(data, codec, output)
    evaluator = None
    for name in arguments.models:
        efforts = [
            effort
            for effort in arguments.efforts
            if not (name in BASELINES and effort == "low")
            and not (output / f"{name}_{effort}_{arguments.phase}.json").exists()
        ]
        if not efforts:
            continue
        upscaler = None
        network = None
        if name in UPSCALERS:
            upscaler = load_upscaler_file(
                str(arguments.weights / "Steppe-AyVAE-2D" / f"steppe_ayvae_2d_{name}.safetensors")
            )
            upscaler.model.cuda()
        elif BASELINES[name]:
            network = ModelLoader().load_from_file(str(BASELINES[name]))
            assert isinstance(network, ImageModelDescriptor) and network.scale == 2
            network = network.cuda().eval()
            dtype = torch.bfloat16 if network.supports_bfloat16 else torch.float32
            network = network.to(dtype=dtype)
            print(name, dtype, flush=True)
        cache = {}
        for effort in efforts:
            path = output / f"{name}_{effort}_{arguments.phase}.json"

            def render(index: int) -> torch.Tensor:
                """RGB [1,3,1024,1024] on GPU, in [0,1] before final clipping."""
                code = low[index : index + 1]
                if upscaler:
                    if index in cache:
                        high = cache[index]
                    else:
                        high = upscaler.upscale(code, UpscaleSettings(seed=index))
                        if arguments.phase == "quality" and len(efforts) > 1:
                            cache[index] = high
                    return codec.decode(high, effort=effort)[0]
                pixels = codec.decode(code, effort=effort)[0].clamp(0, 1)
                if network:
                    return network(pixels.to(dtype=dtype)).float()
                return torch.nn.functional.interpolate(
                    pixels, scale_factor=2, mode="bicubic", align_corners=False
                )

            def predict(indices: torch.Tensor) -> torch.Tensor:
                """Integer indices [B] to RGB [B,3,1024,1024] on GPU, before final clipping."""
                return torch.cat([render(index) for index in indices.tolist()])

            if arguments.phase == "time":
                time_predictions(render, path, arguments.smoke)
            else:
                if evaluator is None:
                    evaluator = build_fid_evaluator(data, BENCHMARK_CACHE_DIRECTORY / DATASET, 1024)
                print("Quality", path.stem, flush=True)
                result = evaluate_quality(predict, data, evaluator, 1024, None, 0)
                print(path.stem, result, flush=True)
                path.write_text(json.dumps(result, indent=2) + "\n")
        cache.clear()
        network = upscaler = None
        gc.collect()
        torch.cuda.empty_cache()


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["time", "quality", "translators"], required=True)
    parser.add_argument(
        "--models", choices=[*BASELINES, *UPSCALERS], nargs="+", default=[*BASELINES, *UPSCALERS]
    )
    parser.add_argument("--efforts", choices=EFFORTS, nargs="+", default=EFFORTS)
    parser.add_argument("--weights", type=Path, default=REPOSITORY_ROOT.parent / "Steppe2HF")
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=OUTPUT,
        help="Use a new directory after changing any weights.",
    )
    parser.add_argument("--smoke", action="store_true")
    arguments = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.hub.set_dir(str(MODELS_DIRECTORY / "torch/hub"))
    output = arguments.output_directory
    if arguments.smoke:
        output = output / "smoke"
    output.mkdir(exist_ok=True, parents=True)
    if arguments.phase == "translators":
        translator_timings(arguments.weights, output, arguments.smoke)
    else:
        benchmark(arguments, output)


if __name__ == "__main__":
    main()
