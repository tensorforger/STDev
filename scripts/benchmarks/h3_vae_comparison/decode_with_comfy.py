"""
Stage 1 of the H3 decoder comparison: the 1000 Axis-V1 1024 crops (ground truth of data/benchmarks/
axis_v1_1k_flux2_2x, the same crops as the autoresearch_6 benchmark) are encoded once with the ComfyUI MiniMax-H3-Image
encoder and decoded inside the ComfyUI runtime by every decoder path: H3 native, ostris, P-H3-Image, and the Steppe
H3 -> FLUX.2 translators (1-step and 30-step base) followed by the FLUX.2 small decoder. Decoded PNGs go to
outputs/benchmarks/h3_vae_comparison/<path>/<name>.png; batch 1 latency / peak VRAM of the full latent -> pixels path at 1024
and 2048 px go to outputs/benchmarks/h3_vae_comparison/speed.json. Metrics: compute_metrics.py (STDev venv).

Run with the ComfyUI Python (ComfyUI itself must be stopped, it needs the whole GPU):
    cd ~/comfyui && .venv/bin/python ~/ML/STDev/scripts/benchmarks/h3_vae_comparison/decode_with_comfy.py [--paths h3 p_h3] [--limit 8]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

COMFY_ROOT = Path.home() / "comfyui"
ML_ROOT = Path(__file__).resolve().parents[4]
STDEV_ROOT = ML_ROOT / "STDev"
DATASET_DIRECTORY = STDEV_ROOT / "data" / "benchmarks" / "axis_v1_1k_flux2_2x"
OUTPUT_DIRECTORY = STDEV_ROOT / "outputs" / "benchmarks" / "h3_vae_comparison"
TRANSLATOR_DIRECTORY = ML_ROOT / "Steppe-H3-to-Flux.2"
H3_ENCODER = "minimax_h3_image_vae_fp16.safetensors"
FLUX2_DECODER = "flux2-vae_small.safetensors"
# path name -> (H3 decoder file) or (translator file, FLUX.2 decoder file)
DECODERS = {
    "h3": "minimax_h3_image_vae_fp16.safetensors",
    "ostris": "ostris_h3_image_vae_fp16.safetensors",
    "p_h3": "p-h3-image_vae_bf16.safetensors",
}
TRANSLATORS = {
    "steppe_1step": "steppe_h3_to_flux_2_200M_1step.safetensors",
    "steppe_base": "steppe_h3_to_flux_2_200M_base.safetensors",
}
SPEED_SIZES = (1024, 2048)
WARMUP_ITERATIONS = 3
SPEED_ITERATIONS = 10

sys.path.insert(0, str(COMFY_ROOT))
sys.path.insert(0, str(ML_ROOT / "ComfyUI-Steppe"))


def load_ground_truth(name: str) -> torch.Tensor:
    """
    returns:
        image: [1, 1024, 1024, 3], RGB, values: [0...1], dtype: torch.float32 (ComfyUI IMAGE)
    """
    image = Image.open(DATASET_DIRECTORY / "ground_truth" / f"{name}.png").convert("RGB")
    return torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0)[None]


def save_png(image: torch.Tensor, path: Path) -> None:
    """
    args:
        image: [..., H, W, 3] ComfyUI IMAGE, the last image is saved
    """
    array = image.reshape(-1, *image.shape[-3:])[-1].clamp(0, 1).mul(255).round().to(torch.uint8).cpu().numpy()
    Image.fromarray(array).save(path)


def encode_all(names: list[str]) -> torch.Tensor:
    """
    returns:
        latents: [N, 24, 1, 64, 64], ComfyUI H3-Image latents, cached in OUTPUT_DIRECTORY/latents_h3.pt
    """
    import comfy.sd
    import comfy.utils
    import folder_paths

    cache = OUTPUT_DIRECTORY / "latents_h3.pt"
    if cache.exists():
        cached = torch.load(cache)
        if cached["names"][: len(names)] == names:
            return cached["latents"][: len(names)]
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(folder_paths.get_full_path_or_raise("vae", H3_ENCODER)))
    latents = []
    for index, name in enumerate(names):
        latents.append(vae.encode(load_ground_truth(name)).float().cpu())
        if index % 100 == 0:
            print(f"encode {index}/{len(names)} {tuple(latents[-1].shape)}", flush=True)
    latents = torch.cat(latents)
    torch.save({"names": names, "latents": latents}, cache)
    return latents


def make_decode(path_name: str):
    """
    returns:
        function: ComfyUI H3 latents [1, 24, 1, h, w] -> ComfyUI IMAGE [1, H, W, 3]
    """
    import comfy.sd
    import comfy.utils
    import folder_paths

    def load_vae(file_name: str):
        return comfy.sd.VAE(sd=comfy.utils.load_torch_file(folder_paths.get_full_path_or_raise("vae", file_name)))

    if path_name in DECODERS:
        vae = load_vae(DECODERS[path_name])
        return lambda latents: vae.decode(latents)

    from steppe import TranslateSettings, load_translator

    translator = load_translator(str(TRANSLATOR_DIRECTORY / TRANSLATORS[path_name]), dtype=torch.bfloat16)
    translator.model.to("cuda")
    decoder = load_vae(FLUX2_DECODER)
    settings = TranslateSettings()  # null hff, guidance 1, recommended steps: as the official benchmark

    def decode(latents: torch.Tensor) -> torch.Tensor:
        return decoder.decode(translator.translate(latents.cuda(), settings))

    return decode


@torch.no_grad()
def measure_speed(decode, latents: torch.Tensor) -> dict[str, float]:
    for _ in range(WARMUP_ITERATIONS):
        decode(latents)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    timings = []
    for _ in range(SPEED_ITERATIONS):
        start = time.perf_counter()
        decode(latents)
        torch.cuda.synchronize()
        timings.append((time.perf_counter() - start) * 1000)
    return {
        "latency_ms": float(np.mean(timings)),
        "latency_p95_ms": float(np.percentile(timings, 95)),
        "peak_vram_gb": torch.cuda.max_memory_allocated() / 2**30,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", nargs="*", default=[*DECODERS, *TRANSLATORS])
    parser.add_argument("--limit", type=int, default=None, help="first N images only (smoke test)")
    parser.add_argument("--skip-speed", action="store_true")
    arguments = parser.parse_args()

    import comfy.model_management

    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    names = json.loads((DATASET_DIRECTORY / "manifest.json").read_text())["sample_names"][: arguments.limit]
    latents = encode_all(names)
    speed_path = OUTPUT_DIRECTORY / "speed.json"
    speed = json.loads(speed_path.read_text()) if speed_path.exists() else {}
    for path_name in arguments.paths:
        decode = make_decode(path_name)
        directory = OUTPUT_DIRECTORY / path_name
        directory.mkdir(exist_ok=True)
        start = time.perf_counter()
        for index, name in enumerate(names):
            target = directory / f"{name}.png"
            if not target.exists():
                save_png(decode(latents[index : index + 1]), target)
            if index % 100 == 0:
                print(f"{path_name} {index}/{len(names)} {time.perf_counter() - start:.0f} s", flush=True)
        if not arguments.skip_speed:
            speed[path_name] = {}
            for size in SPEED_SIZES:
                grid = size // 16
                scaled = torch.nn.functional.interpolate(latents[:1, :, 0], size=(grid, grid), mode="bilinear")[:, :, None]
                speed[path_name][str(size)] = measure_speed(decode, scaled)
                print(f"{path_name} {size}: {speed[path_name][str(size)]}", flush=True)
            speed_path.write_text(json.dumps(speed, indent=2) + "\n")
        del decode
        comfy.model_management.unload_all_models()
        comfy.model_management.soft_empty_cache()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    with torch.inference_mode():
        main()
