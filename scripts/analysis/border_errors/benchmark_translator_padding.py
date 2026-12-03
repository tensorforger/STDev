"""Move or replace the artificial H3 padding while holding the real image and encoder fixed."""
import json
import sys
import time

import numpy as np
import torch
from benchmark_border_multires import (
    FLUX2_DECODER,
    H3_ENCODER,
    OUTPUT,
    STDEV_ROOT,
    TRANSLATOR_DIRECTORY,
    TRANSLATORS,
    Accumulator,
    load_vae,
    pixel_array,
    profiles,
    select_images,
)
from PIL import Image, ImageOps


@torch.inference_mode()
def main() -> None:
    sys.argv = [sys.argv[0]]
    from steppe import TranslateSettings, load_translator

    height, width = 1056, 1072
    paths = select_images()
    h3_vae, flux_vae = load_vae(H3_ENCODER), load_vae(FLUX2_DECODER)
    translator = load_translator(str(TRANSLATOR_DIRECTORY / TRANSLATORS["steppe_1step"]), dtype=torch.bfloat16)
    translator.model.to("cuda")
    names = ["replicate_br", "reflect_br", "replicate_tl", "reflect_tl", "zero_br"]
    directory = OUTPUT / "padding_1056x1072"
    directory.mkdir(parents=True, exist_ok=True)
    accumulators = {name: Accumulator(height, width) for name in names}
    latent_profiles = {name: [] for name in names}
    for index, path in enumerate(paths):
        start = time.perf_counter()
        with Image.open(path) as image:
            truth = np.array(ImageOps.fit(ImageOps.exif_transpose(image).convert("RGB"), (width, height),
                                         method=Image.Resampling.LANCZOS), dtype=np.float32)
        pixels = torch.from_numpy(truth / 255)[None]
        source = h3_vae.encode(pixels)
        reference = flux_vae.encode(pixels)
        latent_height, latent_width = source.shape[-2:]
        pad_height, pad_width = -latent_height % 4, -latent_width % 4
        for name in names:
            top_left = name.endswith("_tl")
            mode = name.split("_")[0]
            mode = "constant" if mode == "zero" else mode
            top, left = (pad_height, pad_width) if top_left else (0, 0)
            padding = (left, pad_width-left, top, pad_height-top)
            padded = torch.nn.functional.pad(source[:, :, 0].float(), padding, mode=mode)[:, :, None]
            predicted = translator.translate(padded.cuda(), TranslateSettings())[:, :,
                top:top+latent_height, left:left+latent_width]
            assert predicted.shape == reference.shape
            latent_error = (predicted - reference).abs().mean(1)[0].numpy()
            latent_profiles[name].append(profiles(np.repeat(np.repeat(latent_error, 16, 0), 16, 1)))
            reconstructed = pixel_array(flux_vae.decode(predicted))
            accumulators[name].add(reconstructed - truth)
            if index < 2:
                Image.fromarray(reconstructed.round().astype(np.uint8)).save(directory / f"{index:02d}_{name}.jpg", quality=97)
        print(f"padding {index+1}/{len(paths)} {time.perf_counter()-start:.2f}s", flush=True)
    for name, accumulator in accumulators.items():
        accumulator.save(directory / f"{name}.npz")
        np.save(directory / f"{name}_latent_profiles.npy", np.stack(latent_profiles[name]))
    (directory / "manifest.json").write_text(json.dumps({"height": height, "width": width,
        "images": [str(path.relative_to(STDEV_ROOT)) for path in paths], "paths": names}, indent=2))


if __name__ == "__main__":
    main()
