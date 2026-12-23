"""Write matching JPEG previews for Steppe examples in ComfyUI's template browser.

Bundled examples have different filenames from their Hugging Face counterparts. Match
the actual graph contents so an unrelated workflow can never inherit a preview. For the
1.x examples use the original demo output or a frame from the video under legacy/.
The optional catalog output covers every 2.0 example, including the ones hosted only
in the model repositories. Keep that folder in the separate GitHub assets repository.
"""

import argparse
from pathlib import Path

from make_ayvae_comparisons import DEFAULT_MANIFEST, composite, read_specs
from PIL import Image, ImageOps

SIZE = 560
CATALOG_SIZE = 200
CENTERS = {
    "aviator": (0.5, 0.13),
    "badger": (0.5, 0.07),
    "bike_shop": (0.5, 0.12),
    "dust": (0.5, 0.02),
    "embroidered_turban": (0.5, 0.2),
    "embroidery": (0.5, 0.29),
    "explorer": (0.5, 0.1),
    "falconer": (0.5, 0.18),
    "ginkgo": (0.5, 0.19),
    "greenhouse": (0.5, 0.12),
    "h3_video_steppe_upscale_spatiotemporal": (0.5, 0.22),
    "highland": (0.5, 0.07),
    "knight": (0.5, 0.08),
    "lantern_rain": (0.5, 0.08),
    "mohair": (0.5, 0.32),
    "moss_image_steppe_image_upscale_4x": (0.5, 0.96),
    "opera": (0.5, 0.04),
    "porcelain": (0.5, 0.36),
    "pottery": (0.5, 0.38),
    "racer": (0.5, 0.0),
    "record_collector": (0.5, 0.34),
    "robot": (0.5, 0.0),
    "samurai": (0.5, 0.2),
    "saxophone": (0.5, 0.04),
    "scooter": (0.5, 0.11),
    "sicilian_label": (0.5, 0.31),
    "sunflowers": (0.5, 0.32),
    "tailor": (0.5, 0.15),
    "visor": (0.5, 0.0),
}


def thumbnail(source: Image.Image, name: str) -> Image.Image:
    """Preserve isolated subjects and show alpha on the gallery checkerboard."""
    if source.mode == "RGBA":
        opaque = source.getchannel("A").point(lambda x: 255 if x >= 32 else 0)
        bounds = opaque.getbbox()
        if bounds is None:
            raise ValueError(f"Empty alpha channel in {name}")
        subject = ImageOps.contain(
            source.crop(bounds), (SIZE - 38, SIZE - 38), Image.Resampling.LANCZOS
        )
        canvas = Image.new("RGBA", (SIZE, SIZE))
        canvas.paste(subject, ((SIZE - subject.width) // 2, (SIZE - subject.height) // 2))
        return composite(canvas)
    if name == "krea_2_steppe_image_upscale_4x":
        # Start below the typeset title in this poster.
        source = source.crop((0, round(source.height * 0.29), source.width, source.height))
    return ImageOps.fit(
        source.convert("RGB"),
        (SIZE, SIZE),
        method=Image.Resampling.LANCZOS,
        centering=CENTERS.get(name, (0.5, 0.5)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--input-directory", type=Path, required=True)
    parser.add_argument("--models-directory", type=Path, required=True)
    parser.add_argument("--example-directory", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path)
    parser.add_argument("--catalog-directory", type=Path)
    args = parser.parse_args()
    output = args.output_directory or args.example_directory
    output.mkdir(parents=True, exist_ok=True)
    if args.catalog_directory:
        args.catalog_directory.mkdir(parents=True, exist_ok=True)
    originals = {}
    for spec in read_specs(args.manifest):
        if not spec.workflow:
            continue
        workflow = args.models_directory / spec.repository / spec.workflow
        result = args.input_directory / spec.images[spec.result_index]
        originals[workflow.read_bytes()] = (spec.name, result)
        if args.catalog_directory:
            with Image.open(result) as image:
                preview = thumbnail(image, spec.name)
            preview.resize((CATALOG_SIZE, CATALOG_SIZE), Image.Resampling.LANCZOS).save(
                args.catalog_directory / f"{spec.name}.jpg",
                quality=88,
                subsampling=0,
                optimize=True,
                progressive=True,
            )
    for example in sorted(args.example_directory.glob("*.json")):
        legacy = args.input_directory / "legacy" / f"{example.stem}.png"
        match = originals.get(example.read_bytes())
        if match is None and not legacy.is_file():
            raise ValueError(f"No matching output for {example.name}")
        name, result = match or (example.stem, legacy)
        with Image.open(result) as image:
            preview = thumbnail(image, name)
        preview.save(
            output / f"{example.stem}.jpg",
            quality=91,
            subsampling=0,
            optimize=True,
            progressive=True,
        )
        print(f"{example.name}  <-  {result.name}", flush=True)


if __name__ == "__main__":
    main()
