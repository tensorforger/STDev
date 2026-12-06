"""
4096² FLUX.2 decoding on low VRAM: native ComfyUI paths, (optional) third-party tiled decoders and our local decoders,
all through ComfyUI code (fp16 by default). Latency = second run on the first image; VRAM = peak allocated during the
call (weights included, models unloaded before). Quality vs the original small decoder untiled decode (reference) and
vs the ground truth.

Third-party methods (prefix `third_`) import code cloned to dev/flux2_small_vae/third_party/ and only run when listed
explicitly in --methods.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import glob
import json
import time
from pathlib import Path
from typing import Callable

from locations import COMFY, ROOT, THIRD_PARTY_DIRECTORY  # noqa: E402

THIRD = str(THIRD_PARTY_DIRECTORY)
sys.path.insert(0, COMFY)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=4096)
    parser.add_argument("--images", type=int, default=3)
    parser.add_argument("--methods", default="native")
    parser.add_argument("--dtype", default="fp16")
    parser.add_argument("--output", default=f"{ROOT}/outputs/benchmarks/flux2_lowvram_decode_4096")
    args, rest = parser.parse_known_args()
    sys.argv = sys.argv[:1] + rest
    import comfy.model_management as model_management
    import comfy.sd
    import comfy.utils

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]
    cache: dict[str, object] = {}

    def load(name: str):
        if name not in cache:
            if name == "taef2":
                state = comfy.utils.load_torch_file(f"{COMFY}/models/vae_approx/taef2.safetensors")
                renamed = {}
                for key, value in state.items():
                    part, _, index, rest = key.split(".", 3)
                    if part == "decoder":
                        renamed[f"taesd_decoder.{int(index) + 1}.{rest}"] = value  # ComfyUI's decoder starts with Clamp()
                    else:
                        renamed[f"taesd_encoder.{index}.{rest}"] = value
                state = renamed
                vae = comfy.sd.VAE(sd=state, metadata={"tae_latent_channels": 128}, dtype=dtype)
                vae.upscale_ratio = vae.downscale_ratio = 16  # ComfyUI sets 16 only for the 64-channel TAE: tiled TAEF2 is broken natively
                cache[name] = vae
            else:
                paths = {"small": f"{COMFY}/models/vae/flux2-vae_small.safetensors",
                         "full": f"{COMFY}/models/vae/flux2-vae.safetensors",
                         "local_v1": f"{ROOT}/outputs/exports/flux2_small_decoder_local_v1_raw_step33316.safetensors",
                         "local_v2": f"{ROOT}/outputs/exports/flux2_small_decoder_local_v2_raw_step27787.safetensors"}
                cache[name] = comfy.sd.VAE(sd=comfy.utils.load_torch_file(paths[name]), dtype=dtype)
        return cache[name]

    def untiled(name: str) -> Callable:
        return lambda latent: load(name).decode(latent)

    def tiled(name: str, tile: int, overlap: int) -> Callable:
        def run(latent: torch.Tensor) -> torch.Tensor:
            vae = load(name)
            c = vae.spacial_compression_decode()
            return vae.decode_tiled(latent, tile_x=tile // c, tile_y=tile // c, overlap=overlap // c)
        return run

    def auto_fallback(name: str) -> Callable:
        def run(latent: torch.Tensor) -> torch.Tensor:
            vae = load(name)
            model_management.load_models_gpu([vae.patcher], memory_required=vae.memory_used_decode((1, 128, 64, 64), vae.vae_dtype))
            return vae.decode_tiled_(latent).movedim(1, -1)
        return run

    def third_tiled_vae(name: str, fast: bool, tile: int) -> Callable:
        def run(latent: torch.Tensor) -> torch.Tensor:
            import importlib.util
            spec = importlib.util.spec_from_file_location("dazzle_tiled_vae", f"{THIRD}/Dazzle-ComfyUI-TiledDiffusion/tiled_vae.py")
            tiled_vae = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(tiled_vae)
            node = tiled_vae.VAEDecodeTiled_TiledDiffusion()
            return node.process(samples={"samples": latent}, vae=load(name), tile_size=tile, fast=fast)[0]
        return run

    def third_tbg(name: str) -> Callable:
        def run(latent: torch.Tensor) -> torch.Tensor:
            import importlib.util
            spec = importlib.util.spec_from_file_location("tbg_nodes", f"{THIRD}/ComfyUI-TBG-Takeaways/tbg_nodes.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module.VAEDecodeColorFix().decode(load(name), {"samples": latent})[0]
        return run

    native = {
        "small_VAEDecode": untiled("small"),
        "small_VAEDecodeTiled_512_64": tiled("small", 512, 64),
        "small_VAEDecodeTiled_1024_128": tiled("small", 1024, 128),
        "small_auto_fallback_tiled": auto_fallback("small"),
        "local_v1_VAEDecode": untiled("local_v1"),
        "local_v1_VAEDecodeTiled_512_64": tiled("local_v1", 512, 64),
        "local_v2_VAEDecodeTiled_512_64": tiled("local_v2", 512, 64),
        "full_VAEDecode": untiled("full"),
        "full_VAEDecodeTiled_512_64": tiled("full", 512, 64),
        "taef2_VAEDecode": untiled("taef2"),
        "taef2_VAEDecodeTiled_512_64": tiled("taef2", 512, 64),
    }
    third = {
        "third_small_TiledVAE_exact_1024": third_tiled_vae("small", False, 1024),
        "third_small_TiledVAE_fast_1024": third_tiled_vae("small", True, 1024),
        "third_small_TBG_ColorFix": third_tbg("small"),
        "third_small_TiledVAE_fast_512": third_tiled_vae("small", True, 512),
        "third_small_TiledVAE_fast_768": third_tiled_vae("small", True, 768),
        "third_small_TiledVAE_exact_512": third_tiled_vae("small", False, 512),
    }
    selected = args.methods.split(",")
    methods = dict(native) if "native" in selected else {}
    methods.update({k: v for k, v in {**native, **third}.items() if k in selected})
    if "small_VAEDecode" not in methods:
        methods = {"small_VAEDecode": native["small_VAEDecode"], **methods}
    methods = {"small_VAEDecode": methods.pop("small_VAEDecode"), **methods}

    files = sorted(glob.glob(f"{ROOT}/data/sources/4klsdb_subset/hr/*.png"))[40:40 + args.images]
    latents, truths = [], []
    for file in files:
        image = Image.open(file).convert("RGB")
        w, h = image.size
        side = min(w, h)
        image = image.crop(((w - side) // 2, (h - side) // 2, (w - side) // 2 + side, (h - side) // 2 + side)).resize((args.size, args.size), Image.LANCZOS)
        pixels = torch.from_numpy(np.array(image)).float().div(255)[None]
        latents.append(load("small").encode(pixels).cpu())
        truths.append(pixels[0])

    def lowpass(x: torch.Tensor) -> torch.Tensor:
        return F.avg_pool2d(x.permute(2, 0, 1)[None], 32)

    results: dict[str, dict] = {}
    references: list[torch.Tensor] = []
    for name, method in methods.items():
        row: dict[str, list[float]] = {k: [] for k in ("time_s", "peak_gib", "psnr_ref", "psnr_gt", "color_shift", "lowpass_drift")}
        try:
            for index, latent in enumerate(latents):
                for _ in range(2 if index == 0 else 1):
                    model_management.unload_all_models()
                    model_management.soft_empty_cache()
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    base = torch.cuda.memory_allocated()
                    start = time.time()
                    out = method(latent)
                    torch.cuda.synchronize()
                    elapsed = time.time() - start
                    peak = (torch.cuda.max_memory_allocated() - base) / 2**30
                out = out.float().cpu().reshape(args.size, args.size, 3).clamp(0, 1)
                if name == "small_VAEDecode":
                    references.append(out)
                reference = references[index]
                if index == 0:
                    row["time_s"].append(elapsed)
                row["peak_gib"].append(peak)
                row["psnr_ref"].append((-10 * torch.log10((out - reference).pow(2).mean().clamp_min(1e-12))).item())
                row["psnr_gt"].append((-10 * torch.log10((out - truths[index]).pow(2).mean())).item())
                row["color_shift"].append((out - reference).mean((0, 1)).abs().mean().item())
                row["lowpass_drift"].append((lowpass(out) - lowpass(reference)).abs().mean().item())
                if index == 0:
                    y = x = args.size // 2 - 384
                    Image.fromarray((out[y:y + 768, x:x + 768].numpy() * 255).round().astype(np.uint8)).save(output / f"crop_{name}.png")
                del out
        except Exception as error:  # report and continue with the next method
            print(name, "FAILED", repr(error)[:300], flush=True)
            continue
        results[name] = {k: round(float(np.mean(v)), 4) for k, v in row.items()}
        results[name]["peak_gib"] = round(float(np.max(row["peak_gib"])), 3)
        print(name, json.dumps(results[name]), flush=True)
    previous = json.loads((output / "results.json").read_text())["results"] if (output / "results.json").exists() else {}
    previous.update(results)
    (output / "results.json").write_text(json.dumps({"settings": vars(args), "results": previous}, indent=2))


if __name__ == "__main__":
    with torch.inference_mode():
        main()
