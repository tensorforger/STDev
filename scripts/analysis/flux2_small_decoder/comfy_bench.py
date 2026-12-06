"""Measure ComfyUI-native decode (VAEDecode / VAEDecodeTiled code paths) of a FLUX.2 VAE file: peak VRAM, time, tiled vs untiled error."""
import argparse
import sys
import time

from locations import COMFY, SOURCES_DIRECTORY  # noqa: E402

sys.argv = sys.argv[:1] + [a for a in sys.argv[1:]]
sys.path.insert(0, COMFY)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vae", required=True)
    parser.add_argument("--image", default=f"{SOURCES_DIRECTORY}/4klsdb_subset/hr/100585.png")
    parser.add_argument("--size", type=int, default=4096)
    parser.add_argument("--latent-cache", default="")
    parser.add_argument("--modes", default="full,tiled")
    parser.add_argument("--tile", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=64)
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--save", default="")
    args, rest = parser.parse_known_args()
    sys.argv = sys.argv[:1] + rest
    import comfy.model_management as mm
    import comfy.sd
    import comfy.utils

    state_dict = comfy.utils.load_torch_file(args.vae)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    vae = comfy.sd.VAE(sd=state_dict, dtype=dtype)
    import os
    if args.latent_cache and os.path.exists(args.latent_cache):
        latent = torch.load(args.latent_cache)
    else:
        image = Image.open(args.image).convert("RGB")
        w, h = image.size
        side = min(w, h)
        image = image.crop(((w - side) // 2, (h - side) // 2, (w - side) // 2 + side, (h - side) // 2 + side)).resize((args.size, args.size), Image.LANCZOS)
        pixels = torch.from_numpy(np.asarray(image)).float().div(255).unsqueeze(0)
        latent = vae.encode(pixels)
        if args.latent_cache:
            torch.save(latent.cpu(), args.latent_cache)
    print("latent", tuple(latent.shape), "dtype", vae.vae_dtype)
    results = {}
    for mode in args.modes.split(","):
        mm.unload_all_models()
        mm.soft_empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        start = time.time()
        if mode == "full":
            out = vae.decode(latent)
        else:
            c = vae.spacial_compression_decode()
            out = vae.decode_tiled(latent, tile_x=args.tile // c, tile_y=args.tile // c, overlap=args.overlap // c)
        torch.cuda.synchronize()
        elapsed = time.time() - start
        peak = (torch.cuda.max_memory_allocated() - base) / 2**30
        reserved = torch.cuda.max_memory_reserved() / 2**30
        out = out.float().cpu()
        results[mode] = out
        print(f"{mode}: time {elapsed:.2f}s peak_alloc {peak:.2f} GiB peak_reserved {reserved:.2f} GiB shape {tuple(out.shape)}")
        if args.save:
            Image.fromarray((out[0].clamp(0, 1).numpy() * 255).round().astype(np.uint8)).save(f"{args.save}_{mode}.png")
    if "full" in results and "tiled" in results:
        a, b = results["full"][0], results["tiled"][0]
        diff = (a - b)
        print("tiled vs full: mean abs", diff.abs().mean().item(), "psnr", (-10 * torch.log10(diff.pow(2).mean())).item(),
              "mean color shift per channel", diff.mean(dim=(0, 1)).tolist())


if __name__ == "__main__":
    with torch.inference_mode():
        main()
