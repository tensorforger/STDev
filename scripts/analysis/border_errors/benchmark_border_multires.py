"""Run paired H3 translator / VAE border benchmarks using the released ComfyUI path."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "h3_vae_comparison"))

from decode_with_comfy import (  # noqa: E402
    FLUX2_DECODER,
    H3_ENCODER,
    STDEV_ROOT,
    TRANSLATOR_DIRECTORY,
    TRANSLATORS,
)

OUTPUT = STDEV_ROOT / "outputs/analysis/border_multires"
RESOLUTIONS = ((1024, 1024), (1040, 1024), (1024, 1040), (1056, 1072),
               (768, 1344), (784, 1360), (2048, 4096), (2032, 4080))
SIDES = ("top", "bottom", "left", "right")


def select_images() -> list[Path]:
    """Select one sufficiently large original from each Axis category."""
    images = []
    for directory in sorted((STDEV_ROOT / "data/sources/axis-v1_1k").iterdir()):
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.jpg")):
            with Image.open(path) as image:
                if min(image.size) >= 4096:
                    images.append(path)
                    break
    return images


def profiles(values: np.ndarray, margin: int = 64) -> np.ndarray:
    """Mean spatial error by distance from each side; input [H,W,...], output [4,128,...]."""
    return np.stack((values[:128, margin:-margin].mean(1),
                     values[-128:, margin:-margin].mean(1)[::-1],
                     values[margin:-margin, :128].mean(0),
                     values[margin:-margin, -128:].mean(0)[::-1]))


def load_vae(name: str) -> object:
    import comfy.sd
    import comfy.utils
    import folder_paths

    return comfy.sd.VAE(sd=comfy.utils.load_torch_file(folder_paths.get_full_path_or_raise("vae", name)))


def pixel_array(image: torch.Tensor) -> np.ndarray:
    """Input [1,H,W,3] or [1,1,H,W,3], RGB [0,1]; output [H,W,3] RGB [0,255], float32."""
    return image.reshape(-1, *image.shape[-3:])[-1].float().cpu().clamp(0, 1).numpy() * 255


class Accumulator:
    def __init__(self, height: int, width: int) -> None:
        self.sums = np.zeros((height, width, 4), dtype=np.float32)
        self.profile_list = []

    def add(self, delta: np.ndarray) -> None:
        """Input delta: [H,W,3], signed 8-bit RGB error."""
        mae = np.abs(delta).mean(2)
        self.sums[:, :, :3] += delta
        self.sums[:, :, 3] += mae
        self.profile_list.append(np.concatenate((profiles(delta), profiles(mae)[..., None]), axis=-1))

    def save(self, path: Path) -> None:
        count = len(self.profile_list)
        average = self.sums / count
        np.savez_compressed(path, signed_rgb=average[:, :, :3], mae=average[:, :, 3],
                            profiles=np.stack(self.profile_list))


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--sizes", nargs="+", default=[f"{h}x{w}" for h, w in RESOLUTIONS])
    parser.add_argument("--base", action="store_true")
    arguments = parser.parse_args()
    sys.argv = [sys.argv[0]]
    from steppe import TranslateSettings, load_translator

    OUTPUT.mkdir(parents=True, exist_ok=True)
    paths = select_images()[:arguments.limit]
    print("Images:", [str(path.relative_to(STDEV_ROOT)) for path in paths], flush=True)
    h3_vae = load_vae(H3_ENCODER)
    flux_vae = load_vae(FLUX2_DECODER)
    translator_names = ["steppe_1step"] + (["steppe_base"] if arguments.base else [])
    translators = {name: load_translator(str(TRANSLATOR_DIRECTORY / TRANSLATORS[name]), dtype=torch.bfloat16)
                   for name in translator_names}
    for translator in translators.values():
        translator.model.to("cuda")
    settings = TranslateSettings()
    for size in arguments.sizes:
        height, width = map(int, size.split("x"))
        directory = OUTPUT / size
        directory.mkdir(exist_ok=True)
        names = ["native_h3", "flux_oracle", *translator_names]
        accumulators = {name: Accumulator(height, width) for name in names}
        latent_profiles = {name: [] for name in translator_names}
        for index, path in enumerate(paths):
            start = time.perf_counter()
            with Image.open(path) as image:
                cropped = ImageOps.fit(ImageOps.exif_transpose(image).convert("RGB"), (width, height),
                                       method=Image.Resampling.LANCZOS)
                truth = np.array(cropped, dtype=np.float32)
            pixels = torch.from_numpy(truth / 255)[None]
            h3_latents = h3_vae.encode(pixels)
            flux_latents = flux_vae.encode(pixels)
            assert h3_latents.shape[-2:] == (height // 16, width // 16), h3_latents.shape
            assert flux_latents.shape[-2:] == (height // 16, width // 16), flux_latents.shape

            def record(name: str, reconstruction: torch.Tensor) -> None:
                result = pixel_array(reconstruction)
                assert result.shape == truth.shape, (size, name, result.shape)
                accumulators[name].add(result - truth)
                if index < 2:
                    Image.fromarray(result.round().astype(np.uint8)).save(directory / f"{index:02d}_{name}.jpg", quality=97)

            if index < 2:
                cropped.save(directory / f"{index:02d}_truth.jpg", quality=97)
            record("native_h3", h3_vae.decode(h3_latents))
            record("flux_oracle", flux_vae.decode(flux_latents))
            for name, translator in translators.items():
                predicted = translator.translate(h3_latents.cuda(), settings)
                assert predicted.shape == flux_latents.shape, (predicted.shape, flux_latents.shape)
                latent_delta = (predicted.float().cpu() - flux_latents.float().cpu()).abs().mean(1)[0].numpy()
                # Packed Flux tokens cover 16 pixels; record edge profiles in image-pixel coordinates.
                latent_profiles[name].append(profiles(np.repeat(np.repeat(latent_delta, 16, 0), 16, 1)))
                record(name, flux_vae.decode(predicted))
            print(f"{size} {index+1}/{len(paths)}: {time.perf_counter()-start:.2f}s", flush=True)
        for name, accumulator in accumulators.items():
            accumulator.save(directory / f"{name}.npz")
        for name, values in latent_profiles.items():
            np.save(directory / f"{name}_latent_profiles.npy", np.stack(values))
        (directory / "manifest.json").write_text(json.dumps({"height": height, "width": width,
            "images": [str(path.relative_to(STDEV_ROOT)) for path in paths], "paths": names}, indent=2))
        print(f"{size}: complete", flush=True)


if __name__ == "__main__":
    main()
