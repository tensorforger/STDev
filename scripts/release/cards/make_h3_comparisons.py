"""
Steppe H3 -> FLUX.2 translator comparison cards: the full image (Steppe translation, FLUX.2 small decoder) on the left,
one zoomed region in four versions on the right (2x2, Steppe bottom right), one small caption line at the bottom.
Generated images: the same H3 latent decoded by the MiniMax-H3, ostris and P-H3-Image VAE decoders and by Steppe.
Photos: ground truth, MiniMax-H3, ostris and Steppe (H3 encode of the photo).

Zoom regions live in h3_zooms.json (edit them visually with edit_h3_zooms.py). Input files:
<letter>_{gt,original_vae,ostris_h3_vae,p_h3_vae,translate_flux2_vae}.png in ../comfyui_results_h3.

Run: python scripts/release/cards/make_h3_comparisons.py [--only A C] [--input-directory ../comfyui_results_h3]
"""

import json
from dataclasses import dataclass
from pathlib import Path

import style
from PIL import Image
from style import Card

DEFAULT_INPUT_DIRECTORY = style.ML_ROOT / "comfyui_results_h3"
DEFAULT_OUTPUT_DIRECTORY = style.ML_ROOT / "tensorforger" / "assets" / "steppe_h3"
ZOOMS_FILE = style.CARDS_DIRECTORY / "h3_zooms.json"

PADDING = 32
COLUMN_GAP = 20
TILE_GAP = 12
FOOTER_HEIGHT = 64
BADGE_SIZE = 15
OURS = "translate_flux2_vae"


@dataclass(frozen=True)
class Version:
    suffix: str
    label: str


GROUND_TRUTH = Version("gt", "GROUND TRUTH")
H3 = Version("original_vae", "MINIMAX-H3 VAE")
OSTRIS = Version("ostris_h3_vae", "OSTRIS H3 VAE")
P_H3 = Version("p_h3_vae", "P-H3-IMAGE VAE")
STEPPE = Version(OURS, "STEPPE → FLUX.2 VAE")
# tile order: top left, top right, bottom left, bottom right (Steppe)
GENERATED_VERSIONS = (H3, OSTRIS, P_H3, STEPPE)
PHOTO_VERSIONS = (GROUND_TRUTH, H3, OSTRIS, STEPPE)


@dataclass
class Zoom:
    """center and width of the zoomed region in image pixels; the height follows the tile aspect ratio"""

    center: tuple[float, float]
    width: float


@dataclass
class ComparisonCard:
    name: str
    letter: str
    source: str
    photo: bool
    zoom: Zoom
    settings: str = "hff 0.95, guidance 1.5"

    @property
    def versions(self) -> tuple[Version, ...]:
        return PHOTO_VERSIONS if self.photo else GENERATED_VERSIONS


@dataclass(frozen=True)
class CardLayout:
    image_width: int
    image_height: int
    area_left: int
    tile_width: int
    tile_height: int
    box: style.Box  # zoomed region in image pixels

    def tile_position(self, index: int) -> tuple[int, int]:
        row, column = divmod(index, 2)
        return (
            self.area_left + column * (self.tile_width + TILE_GAP),
            PADDING + row * (self.tile_height + TILE_GAP),
        )


def load_cards(path: Path = ZOOMS_FILE) -> list[ComparisonCard]:
    return [
        ComparisonCard(
            entry["name"],
            entry["letter"],
            entry["source"],
            entry["photo"],
            Zoom(tuple(entry["zoom"]["center"]), entry["zoom"]["width"]),
            entry.get("settings", ComparisonCard.settings),
        )
        for entry in json.loads(path.read_text())
    ]


def save_cards(cards: list[ComparisonCard], path: Path = ZOOMS_FILE) -> None:
    entries = [
        {
            "name": card_spec.name,
            "letter": card_spec.letter,
            "source": card_spec.source,
            "photo": card_spec.photo,
            "settings": card_spec.settings,
            "zoom": {
                "center": [round(card_spec.zoom.center[0], 1), round(card_spec.zoom.center[1], 1)],
                "width": round(card_spec.zoom.width, 1),
            },
        }
        for card_spec in cards
    ]
    path.write_text(json.dumps(entries, indent=2) + "\n")


def zoom_box(zoom: Zoom, aspect: float, image_size: tuple[int, int]) -> style.Box:
    """
    aspect: height / width of the shown tile
    returns: the region in image pixels, shifted inside the image
    """
    half_width = min(zoom.width, image_size[0], image_size[1] / aspect) / 2
    half_height = half_width * aspect
    center_x = min(max(zoom.center[0], half_width), image_size[0] - half_width)
    center_y = min(max(zoom.center[1], half_height), image_size[1] - half_height)
    return (center_x - half_width, center_y - half_height, center_x + half_width, center_y + half_height)


def card_layout(zoom: Zoom, image_size: tuple[int, int]) -> CardLayout:
    """Positions of the image and the four tiles on the card, shared by the generator and the editor."""
    card_width, card_height = style.CARD_SIZE
    image_height = card_height - PADDING - FOOTER_HEIGHT
    image_width = round(image_size[0] * image_height / image_size[1])
    area_left = PADDING + image_width + COLUMN_GAP
    tile_width = (card_width - PADDING - area_left - TILE_GAP) // 2
    tile_height = (image_height - TILE_GAP) // 2
    box = zoom_box(zoom, tile_height / tile_width, image_size)
    return CardLayout(image_width, image_height, area_left, tile_width, tile_height, box)


def crop_tile(image: Image.Image, box: style.Box, size: tuple[int, int]) -> Image.Image:
    return image.resize(size, Image.Resampling.LANCZOS, box=box)


def load_versions(input_directory: Path, card_spec: ComparisonCard) -> dict[str, Image.Image]:
    suffixes = {version.suffix for version in card_spec.versions} | {OURS}
    return {
        suffix: Image.open(input_directory / f"{card_spec.letter}_{suffix}.png").convert("RGB") for suffix in suffixes
    }


def caption(card_spec: ComparisonCard, size: tuple[int, int]) -> str:
    if card_spec.photo:
        return (
            f"{card_spec.source} photo {size[0]}×{size[1]} (CC BY 4.0)  →  MiniMax-H3 VAE encode  →  decoded by each VAE"
            f"   ·   Steppe: H3 → FLUX.2 translator 200M 1-step ({card_spec.settings}) + FLUX.2 small decoder"
        )
    return (
        f"{card_spec.source} {size[0]}×{size[1]}, one latent decoded by each VAE"
        f"   ·   Steppe: H3 → FLUX.2 translator 200M 1-step ({card_spec.settings}) + FLUX.2 small decoder"
    )


def build(card_spec: ComparisonCard, images: dict[str, Image.Image]) -> Image.Image:
    full = images[OURS]
    layout = card_layout(card_spec.zoom, full.size)
    card = Card()
    style.draw_background(card)
    overlay = card.overlay

    shown = full.resize((layout.image_width, layout.image_height), Image.Resampling.LANCZOS)
    image_x, image_y = PADDING, PADDING
    card.paste(shown, (image_x, image_y))
    overlay.rectangle(
        (image_x - 1, image_y - 1, image_x + shown.width + 1, image_y + shown.height + 1), outline=style.BORDER
    )
    scale = layout.image_width / full.width
    left, top, right, bottom = layout.box
    style.draw_region(
        overlay, (image_x + left * scale, image_y + top * scale, image_x + right * scale, image_y + bottom * scale), 2.0
    )

    tile_size = (layout.tile_width, layout.tile_height)
    inset = 12
    for index, version in enumerate(card_spec.versions):
        x, y = layout.tile_position(index)
        card.paste(crop_tile(images[version.suffix], layout.box, tile_size), (x, y))
        ours = version.suffix == OURS
        overlay.rectangle(
            (x - 1, y - 1, x + layout.tile_width + 1, y + layout.tile_height + 1),
            outline=style.ACCENT if ours else style.BORDER,
            width=2 if ours else 1,
            alpha=0.9 if ours else 1.0,
        )
        color = style.ACCENT if ours else (style.TEXT if version is GROUND_TRUTH else style.TEXT_DIM)
        style.draw_badge(overlay, (x + inset, y + inset), version.label, color, BADGE_SIZE)

    footer_y = card.height - FOOTER_HEIGHT / 2
    brand_right = style.draw_brand(overlay, (PADDING, footer_y - 10), 20)
    overlay.text((brand_right + 28, footer_y), caption(card_spec, full.size), style.MONO, 15, style.MUTED, "lm")
    overlay.text(
        (card.width - PADDING, footer_y), "github.com/TensorForger/ComfyUI-Steppe", style.MONO, 15, style.MUTED, "rm"
    )
    return card.render()


def main() -> None:
    parser = style.standard_arguments(__doc__)
    parser.set_defaults(input_directory=DEFAULT_INPUT_DIRECTORY, output_directory=DEFAULT_OUTPUT_DIRECTORY)
    parser.add_argument("--zooms-file", type=Path, default=ZOOMS_FILE)
    parser.add_argument("--only", nargs="*", default=None, help="image letters, e.g. A C")
    arguments = parser.parse_args()
    for card_spec in load_cards(arguments.zooms_file):
        if arguments.only and card_spec.letter not in arguments.only:
            continue
        images = load_versions(arguments.input_directory, card_spec)
        style.save_card(build(card_spec, images), arguments.output_directory, card_spec.name)


if __name__ == "__main__":
    main()
