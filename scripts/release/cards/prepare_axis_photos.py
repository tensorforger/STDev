"""Reproduce the gallery inputs and withheld originals from refine-axis/axis-v1_1k (CC BY 4.0).

Use the original JPEGs. Each photograph is cropped and fitted to the intended high
resolution. Only the downsampled image is supplied to the upscaler. At 1× the photo
itself is the decoder comparison input. The gallery is separate from the benchmark.
"""

import argparse
from pathlib import Path

import style
from make_ayvae_comparisons import DEFAULT_MANIFEST, CardSpec, read_specs
from PIL import Image, ImageOps


def prepare(spec: CardSpec, source: Path, output: Path) -> None:
    """Write the first and (for upscaling) last images, leaving all model predictions alone."""
    photo = spec.photo
    if not photo:
        return
    size = photo.width, photo.height
    target = photo.width * photo.factor, photo.height * photo.factor
    with Image.open(source / photo.source) as original:
        if original.width < target[0] or original.height < target[1]:
            raise ValueError(f"{photo.source} is smaller than the reference")
        result = ImageOps.fit(
            original.convert("RGB"),
            target,
            method=Image.Resampling.LANCZOS,
            centering=photo.centering,
        )
    result.info.clear()
    if photo.factor > 1:
        if len(spec.images) not in (3, 4) or spec.result_index != len(spec.images) - 2:
            raise ValueError(f"{spec.name} needs input, one or two results and a reference")
        write_image(result, output / spec.images[-1])
        result = result.resize(size, Image.Resampling.LANCZOS)
    write_image(result, output / spec.images[0])
    print(f"{photo.source} -> {spec.images[0]}", flush=True)


def write_image(image: Image.Image, destination: Path) -> None:
    """Replace just this file, including when a previous run used hard links for inputs."""
    temporary = destination.with_suffix(".tmp")
    image.save(temporary, format="PNG", compress_level=3)
    temporary.replace(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--source-directory", type=Path, default=style.STDEV_ROOT / "data/sources/axis-v1_1k"
    )
    parser.add_argument("--output-directory", type=Path, required=True)
    args = parser.parse_args()
    args.output_directory.mkdir(exist_ok=True, parents=True)
    for spec in read_specs(args.manifest):
        if spec.photo:
            prepare(spec, args.source_directory, args.output_directory)


if __name__ == "__main__":
    main()
