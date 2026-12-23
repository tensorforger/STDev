"""Compare both Steppe generations from identical 512 px latents on Axis-V1.

Build the inputs once from the same RGB pairs as benchmark_ayvae_2d.py. A route includes
any translator, one spatial doubling and the decoder. Timing always runs the complete route.
Use the release trees adjacent to STDev or pass their parent as --release-directory.
"""

import argparse
import gc
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import torch

from stdev.benchmark.image_quality import ImageBenchmarkSet, build_fid_evaluator, evaluate_quality
from stdev.paths import (
    BENCHMARK_CACHE_DIRECTORY,
    BENCHMARK_DATA_DIRECTORY,
    MODELS_DIRECTORY,
    REPOSITORY_ROOT,
)
from stdev.pipelines.ayvae.rgb_source import load_rgb
from stdev.vaes.flux_2_vae import Flux2VAE
from stdev.vaes.tiny_flux_2_vae import TinyFlux2VAE
from stdev.vaes.tiny_wan_2_1_vae import TinyWan21VAE
from stdev.vaes.vae import VAE
from stdev.weights import weight_path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmark_ayvae_2d import DATASET, OUTPUT, time_predictions
from steppe import (
    LATENT_SPACES,
    TranslateSettings,
    UpscaleSettings,
    load_ayvae,
    load_translator_file,
    load_upscaler_file,
)

SOURCES = {"flux_2": "Flux.2", "wan_2_1": "Wan2.1", "h3": "H3"}
NATIVE = {
    "20M": ["tiny", "small", "full"],
    "200M": ["tiny", "small", "full"],
}
AYVAE = {"20M": ["medium", "high"], "100M": ["medium", "high"], "500M": ["medium", "high"]}


@dataclass(frozen=True)
class Recipe:
    """Keep the one-step comparison separate from optional H3 detail checks."""

    translator: str = "1step"
    hff: float = -1.0
    guidance: float = 1.0


H3_VARIANTS = {
    "four_steps": Recipe(translator="base"),
    "hff080": Recipe(hff=0.8),
    "hff090": Recipe(hff=0.9),
    "hff090_guidance16": Recipe(hff=0.9, guidance=1.6),
}


def input_latents(data: ImageBenchmarkSet, source: str, output: Path) -> torch.Tensor:
    """CPU latents in ComfyUI layout [N,C,H,W] for 512² sources, one row per photo."""
    file = output / f"{source}_inputs.pt"
    if not file.exists():
        print(f"Preparing {source} inputs", flush=True)
        if source == "flux_2":
            normalized = torch.load(
                data.dataset_directory / "latents.pt", map_location="cpu", weights_only=True
            )[: len(data)]
            assert normalized.shape == (len(data), 32, 64, 64)
            codes = LATENT_SPACES[source].pack(normalized.unsqueeze(2)).squeeze(2)
        else:
            encoder = load_rgb("wan21" if source == "wan_2_1" else "h3image")
            batches = []
            for start in range(0, len(data), 8):
                pictures = data.load_pixels(
                    data.low_resolution_directory, data.sample_names[start : start + 8]
                )
                batches.append(encoder.encode(pictures).cpu())
            normalized = torch.cat(batches)
            space = LATENT_SPACES["h3_image" if source == "h3" else source]
            codes = space.denormalize(normalized).squeeze(2)
            assert torch.allclose(space.normalize(codes.unsqueeze(2)), normalized, atol=1e-6)
        torch.save(codes.contiguous(), file)
    codes = torch.load(file, map_location="cpu", weights_only=True)
    channels, side = {"flux_2": (128, 32), "wan_2_1": (16, 64), "h3": (24, 32)}[source]
    assert codes.shape == (len(data), channels, side, side) and torch.isfinite(codes).all()
    return codes


def native_decoder(space: str, decoder: str) -> VAE:
    """Use the benchmark wrappers for the original VAE spaces."""
    if space == "flux_2":
        if decoder == "tiny":
            return TinyFlux2VAE(str(weight_path("taef2")), dtype=torch.bfloat16)
        folder = (
            weight_path("flux2_small_decoder")
            if decoder == "small"
            else weight_path("flux2_vae").parent
        )
        return Flux2VAE(str(folder), dtype=torch.bfloat16)
    if decoder == "tiny":
        return TinyWan21VAE(str(weight_path("taew2_1")), dtype=torch.bfloat16)
    return load_rgb("wan21")


def measure_group(
    args: argparse.Namespace,
    output: Path,
    data: ImageBenchmarkSet,
    source: str,
    inputs: torch.Tensor,
    native: bool,
    model: str,
    efforts: list[str],
    recipe: Recipe = Recipe(),
) -> None:
    """Evaluate one upscaler with several decoders. Inputs are ComfyUI latents [N,C,H,W] on CPU."""
    branch = "v1" if native else "v2"
    prefix = f"{source}_{branch}_{model}"
    paths = {e: output / f"{prefix}_{e}_{args.phase}.json" for e in efforts}
    paths = {e: p for e, p in paths.items() if not p.exists()}
    if not paths:
        return
    root = args.release_directory
    destination = "flux_2" if source == "h3" else source
    translator = None
    if native:
        if source == "h3":
            translator = load_translator_file(
                str(root / "Steppe-H3-to-Flux.2/steppe_h3_to_flux_2_200M_1step.safetensors")
            )
        weights = (
            root
            / f"Steppe-{SOURCES[destination]}"
            / f"steppe_{destination}_{model}_1step.safetensors"
        )
    else:
        folder = root / "Steppe2HF"
        path = (
            folder
            / f"Steppe-{SOURCES[source]}-to-AyVAE-2D"
            / f"steppe_{source}_to_ayvae_2d_100M_{recipe.translator}.safetensors"
        )
        translator = load_translator_file(str(path))
        weights = folder / "Steppe-AyVAE-2D" / f"steppe_ayvae_2d_{model}_1step.safetensors"
    if translator:
        translator.model.cuda()
    upscaler = load_upscaler_file(str(weights))
    upscaler.model.cuda()
    cache = {}
    evaluator = None
    for effort, path in paths.items():
        decoder = (
            native_decoder(destination, effort)
            if native
            else load_ayvae(str(root / "Steppe2HF/AyVAE-2D/ayvae_2d.safetensors"), device="cuda")
        )

        def render(index: int) -> torch.Tensor:
            """One [1,3,1024,1024] RGB prediction on CUDA, unit range before clipping."""
            if index in cache:
                large = cache[index]
            else:
                code = inputs[index : index + 1]
                if translator:
                    code = translator.translate(code, TranslateSettings(seed=917))
                settings = UpscaleSettings(seed=index, hff=recipe.hff, guidance=recipe.guidance)
                large = upscaler.upscale(code, settings)
                if args.phase == "quality" and len(paths) > 1:
                    cache[index] = large
            if native:
                normalized = LATENT_SPACES[destination].normalize(large.unsqueeze(2))
                rgb = decoder.decode(normalized)
                return rgb if rgb.ndim == 4 else rgb[:, :, 0]
            return decoder.decode(large, effort=effort)[0]

        def predict(indices: torch.Tensor) -> torch.Tensor:
            """Map indices [B] to RGB [B,3,1024,1024] on GPU, in [0,1] before clipping."""
            return torch.cat([render(index) for index in indices.tolist()])

        if args.phase == "time":
            time_predictions(render, path, args.smoke)
        else:
            if evaluator is None:
                evaluator = build_fid_evaluator(data, BENCHMARK_CACHE_DIRECTORY / DATASET, 1024)
            print("Quality", path.stem, flush=True)
            result = evaluate_quality(predict, data, evaluator, 1024, None, 0)
            print(path.stem, result, flush=True)
            path.write_text(json.dumps(result, indent=2) + "\n")
        decoder = None
        gc.collect()
        torch.cuda.empty_cache()


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["time", "quality"], required=True)
    parser.add_argument("--sources", choices=list(SOURCES), nargs="+", default=list(SOURCES))
    parser.add_argument("--release-directory", type=Path, default=REPOSITORY_ROOT.parent)
    parser.add_argument("--output-directory", type=Path, default=OUTPUT / "routes")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--h3-settings",
        action="store_true",
        help="Run the separate H3 translator and sharpness checks using 500M with High.",
    )
    args = parser.parse_args()
    output = args.output_directory / "smoke" if args.smoke else args.output_directory
    output.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.hub.set_dir(str(MODELS_DIRECTORY / "torch/hub"))
    data = ImageBenchmarkSet(BENCHMARK_DATA_DIRECTORY / DATASET, (), 8 if args.smoke else 1000)
    if args.h3_settings:
        inputs = input_latents(data, "h3", output)
        for variant, recipe in H3_VARIANTS.items():
            path = output / "settings" / variant
            path.mkdir(exist_ok=True, parents=True)
            gc.collect()
            torch.cuda.empty_cache()
            print("H3", variant, flush=True)
            measure_group(args, path, data, "h3", inputs, False, "500M", ["high"], recipe)
        return
    for source in args.sources:
        inputs = input_latents(data, source, output)
        for native, sizes in [(True, NATIVE), (False, AYVAE)]:
            for model, decoders in sizes.items():
                efforts = [e for e in decoders if e != "small" or source != "wan_2_1"]
                gc.collect()
                torch.cuda.empty_cache()
                measure_group(args, output, data, source, inputs, native, model, efforts)


if __name__ == "__main__":
    main()
