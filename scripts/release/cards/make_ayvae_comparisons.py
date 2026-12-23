"""Render matched crops for the AyVAE decoder, translation and upscaling galleries.

Each entry in the manifest identifies a set of PNGs relative to the input directory, in display
order. Upscale comparisons use the full Steppe output at left. The last column can show the
original photograph, withheld from the model. At 1× the left image is the unmodified input.
Zoom coordinates are in input pixels.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import style
from make_flux2_comparisons import Zoom, zoom_box
from PIL import Image, ImageDraw, PngImagePlugin

PADDING = 32
FOOTER = 76
GAP = 12
ROW_GAP = 16
INDEX_SIZE = 38
BADGE_SIZE = 21
DEFAULT_MANIFEST = style.CARDS_DIRECTORY / "ayvae_zooms.json"


@dataclass(frozen=True)
class AxisPhoto:
    """Source relative to refine-axis/axis-v1_1k, dimensions of the input, and crop placement."""

    source: str
    width: int
    height: int
    factor: int
    centering: tuple[float, float]


@dataclass(frozen=True)
class CardSpec:
    repository: str
    name: str
    caption: str
    images: list[str]
    labels: list[str]
    zooms: list[Zoom]
    alpha: bool
    workflow: str | None = None
    photo: AxisPhoto | None = None

    @property
    def result_index(self) -> int:
        """The highlighted image is the model prediction, never the withheld photograph."""
        withheld_photo = self.photo is not None and self.photo.factor > 1
        return len(self.images) - (2 if withheld_photo else 1)


def read_specs(path: Path) -> list[CardSpec]:
    specs = []
    for entry in json.loads(path.read_text()):
        zooms = [
            Zoom((x, y), width, weight[0] if weight else 1.0)
            for x, y, width, *weight in entry.pop("zooms")
        ]
        if "photo" in entry:
            photo = entry["photo"]
            photo["centering"] = tuple(photo["centering"])
            entry["photo"] = AxisPhoto(**photo)
        specs.append(CardSpec(**entry, zooms=zooms))
    return specs


def composite(image: Image.Image) -> Image.Image:
    """Apply the same checkerboard in display space to every RGBA tile."""
    if image.mode != "RGBA":
        return image
    cell = 28
    backdrop = Image.new("RGB", image.size, (93, 100, 110))
    draw = ImageDraw.Draw(backdrop)
    for row in range(0, image.height, cell):
        for column in range(cell * ((row // cell) % 2), image.width, cell * 2):
            draw.rectangle((column, row, column + cell - 1, row + cell - 1), fill=(109, 116, 126))
    backdrop.paste(image, mask=image.getchannel("A"))
    return backdrop


def draw_index(layer: style.Layer, position: style.Point, index: int) -> None:
    x, y = position
    layer.rectangle(
        (x, y, x + INDEX_SIZE, y + INDEX_SIZE),
        fill=style.ACCENT,
        outline=style.BACKGROUND,
        width=1.5,
    )
    layer.text(
        (x + INDEX_SIZE / 2, y + INDEX_SIZE / 2),
        str(index),
        style.MONO_MEDIUM,
        23,
        style.BACKGROUND,
        "mm",
    )


def draw_footer(card: style.Card, caption: str) -> None:
    y = card.height - FOOTER / 2
    brand_right = style.draw_brand(card.overlay, (PADDING, y - 14), 28)
    link = "github.com/TensorForger/ComfyUI-Steppe"
    right = card.width - PADDING
    available = right - brand_right - 74 - style.text_width(link, style.MONO, 21)
    size = min(24, int(available / style.text_width(caption, style.MONO, 24) * 24))
    if size < 19:
        raise ValueError(f"Shorten the caption: {caption}")
    card.overlay.text((brand_right + 34, y), caption, style.MONO, size, style.TEXT_DIM, "lm")
    card.overlay.text((right, y), link, style.MONO, 21, style.MUTED, "rm")


def build(spec: CardSpec, source_directory: Path) -> Image.Image:
    """Match crops on the output grid, applying the same final display resize to all columns."""
    images = []
    for filename in spec.images:
        with Image.open(source_directory / filename) as image:
            if spec.alpha and "A" not in image.getbands():
                raise ValueError(f"Missing alpha in {filename}")
            images.append(image.convert("RGBA" if spec.alpha else "RGB"))
    count = len(images)
    reference = images[0]
    target = images[spec.result_index]
    factor = target.width // reference.width
    if (
        factor not in (1, 2, 4)
        or (reference.width * factor, reference.height * factor) != target.size
    ):
        raise ValueError(f"Unaligned images in {spec.name}")
    if count != len(spec.labels) or any(image.size != target.size for image in images[1:]):
        raise ValueError(f"Invalid columns in {spec.name}")
    if spec.photo and (
        reference.size != (spec.photo.width, spec.photo.height)
        or factor != spec.photo.factor
        or count not in ((3, 4) if factor > 1 else (4,))
    ):
        raise ValueError(f"Invalid photograph or scale in {spec.name}")
    card = style.Card()
    style.draw_background(card)
    overlay = card.overlay
    image_height = card.height - FOOTER - PADDING
    image_width = round(reference.width * image_height / reference.height)
    shown = target if factor > 1 else reference
    card.paste(
        composite(shown.resize((image_width, image_height), Image.Resampling.LANCZOS)),
        (PADDING, PADDING),
    )
    overlay.rectangle(
        (PADDING - 1, PADDING - 1, PADDING + image_width + 1, PADDING + image_height + 1),
        outline=style.BORDER,
    )
    area_left = PADDING + image_width + 20
    tile_width = (card.width - PADDING - area_left - GAP * (count - 1)) // count
    height = image_height - ROW_GAP * (len(spec.zooms) - 1)
    total_weight = sum(zoom.weight for zoom in spec.zooms)
    y = PADDING
    for index, zoom in enumerate(spec.zooms, start=1):
        row_height = round(height * zoom.weight / total_weight)
        if index == len(spec.zooms):
            row_height = PADDING + image_height - y
        box = zoom_box(zoom, row_height / tile_width, reference.size)
        left, top, right, bottom = (round(value * factor) for value in box)
        crop = left, top, right, bottom
        display_box = (
            PADDING + left * image_width / target.width,
            PADDING + top * image_height / target.height,
            PADDING + right * image_width / target.width,
            PADDING + bottom * image_height / target.height,
        )
        style.draw_region(overlay, display_box, 2.5)
        index_y = display_box[1] - INDEX_SIZE
        if index_y < PADDING:
            index_y = display_box[1]
        draw_index(overlay, (display_box[0], index_y), index)
        for column, (image, label) in enumerate(zip(images, spec.labels, strict=True)):
            x = area_left + column * (tile_width + GAP)
            if column == 0 and factor != 1:
                native = reference.resize(
                    (right - left, bottom - top),
                    Image.Resampling.BICUBIC,
                    box=tuple(value / factor for value in crop),
                )
            else:
                native = image.crop(crop)
            tile = native.resize((tile_width, row_height), Image.Resampling.LANCZOS)
            card.paste(composite(tile), (x, y))
            highlight = column == spec.result_index
            overlay.rectangle(
                (x - 1, y - 1, x + tile_width + 1, y + row_height + 1),
                outline=style.ACCENT if highlight else style.BORDER,
                width=2,
            )
            badge_x = x + 12
            if column == 0:
                draw_index(overlay, (badge_x, y + 12), index)
                badge_x += INDEX_SIZE + 5
            color = style.ACCENT if highlight else style.TEXT
            style.draw_badge(overlay, (badge_x, y + 11), label, color, BADGE_SIZE)
        y += row_height + ROW_GAP
    draw_footer(card, spec.caption)
    return card.render()


def save_master(image: Image.Image, path: Path, workflow: Path | None) -> None:
    """Store a portable ComfyUI workflow as PNG metadata when an example is available."""
    metadata = PngImagePlugin.PngInfo()
    if workflow is not None:
        graph = json.loads(workflow.read_text())
        metadata.add_text("workflow", json.dumps(graph, ensure_ascii=True, separators=(",", ":")))
    image.load()
    image.save(path, pnginfo=metadata, optimize=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--input-directory", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument(
        "--workflow-directory",
        type=Path,
        help="Root containing the model repositories with the example JSONs (defaults to the output directory).",
    )
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args()
    source = args.workflow_directory or args.output_directory
    specs = read_specs(args.manifest)
    if args.only and (unknown := set(args.only) - {spec.name for spec in specs}):
        parser.error(f"Unknown card names: {sorted(unknown)}")
    for spec in specs:
        if args.only and spec.name not in args.only:
            continue
        workflow = source / spec.repository / spec.workflow if spec.workflow else None
        directory = args.output_directory / spec.repository / "assets"
        directory.mkdir(parents=True, exist_ok=True)
        card = build(spec, args.input_directory)
        save_master(card, directory / f"{spec.name}.png", workflow)
        card.save(
            directory / f"{spec.name}.jpg",
            quality=94,
            subsampling=0,
            optimize=True,
            progressive=True,
        )
        print(f"{spec.repository} / {spec.name}", flush=True)


if __name__ == "__main__":
    main()
