"""Compare released spatial upscalers with their decode/bicubic controls at padded resolutions."""
import argparse
import json
import sys
import time

import numpy as np
import torch
from benchmark_border_multires import (
    OUTPUT,
    STDEV_ROOT,
    Accumulator,
    load_vae,
    pixel_array,
    select_images,
)
from PIL import Image, ImageOps


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--sizes", nargs="+", default=["1024x1024", "1056x1024", "1024x1056", "1056x1376",
                                                       "2048x4096", "2080x4064"])
    arguments = parser.parse_args()
    sys.argv = [sys.argv[0]]
    import comfy.model_management
    from steppe import UpscaleSettings, load_upscaler

    settings = UpscaleSettings(hff=None)
    images = select_images()[:arguments.limit]
    for vae_name, vae_file, model_directory, model_file in (
        ("flux", "flux2-vae.safetensors", "Steppe-Flux.2", "steppe_flux_2_200M_1step.safetensors"),
        ("wan", "wan_2.1_vae.safetensors", "Steppe-Wan2.1", "steppe_wan_2_1_200M_1step.safetensors")):
        vae = load_vae(vae_file)
        model = load_upscaler(str(STDEV_ROOT.parent / model_directory / model_file), dtype=torch.bfloat16)
        model.model.to("cuda")
        names = [f"{vae_name}_bicubic", f"{vae_name}_1step"]
        for size in arguments.sizes:
            height, width = map(int, size.split("x"))
            directory = OUTPUT / f"upscale_{vae_name}_{size}"
            directory.mkdir(parents=True, exist_ok=True)
            accumulators = {name: Accumulator(height, width) for name in names}
            for index, path in enumerate(images):
                start = time.perf_counter()
                with Image.open(path) as image:
                    cropped = ImageOps.fit(ImageOps.exif_transpose(image).convert("RGB"), (width, height),
                                           method=Image.Resampling.LANCZOS)
                    truth = np.array(cropped, dtype=np.float32)
                low_resolution = torch.nn.functional.interpolate(
                    torch.from_numpy(truth / 255).permute(2, 0, 1)[None],
                    size=(height // 2, width // 2), mode="bilinear", align_corners=False, antialias=True)
                source = vae.encode(low_resolution.permute(0, 2, 3, 1))
                decoded = torch.from_numpy(pixel_array(vae.decode(source))).permute(2, 0, 1)[None]
                baseline = torch.nn.functional.interpolate(decoded, size=(height, width),
                    mode="bicubic", align_corners=False).clamp(0, 255)[0].permute(1, 2, 0).numpy()
                prediction = pixel_array(vae.decode(model.upscale(source.cuda(), settings)))
                assert prediction.shape == truth.shape, (prediction.shape, truth.shape)
                for name, result in zip(names, (baseline, prediction)):
                    accumulators[name].add(result - truth)
                    if index < 2:
                        Image.fromarray(result.round().astype(np.uint8)).save(directory / f"{index:02d}_{name}.jpg", quality=97)
                if index < 2:
                    cropped.save(directory / f"{index:02d}_truth.jpg", quality=97)
                print(f"{vae_name} {size} {index+1}/{len(images)}: {time.perf_counter()-start:.2f}s", flush=True)
            for name, accumulator in accumulators.items():
                accumulator.save(directory / f"{name}.npz")
            (directory / "manifest.json").write_text(json.dumps({"height": height, "width": width,
               "images": [str(path.relative_to(STDEV_ROOT)) for path in images], "paths": names}, indent=2))
        del vae, model
        comfy.model_management.unload_all_models()
        comfy.model_management.soft_empty_cache()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
