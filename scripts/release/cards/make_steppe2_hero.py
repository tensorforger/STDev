"""Typeset the Steppe 2.0 poster before inference and compare the two complete images.

The 896 × 1152 source includes every letter. Both columns on the finished card use
identical source coordinates. No text is replaced or redrawn inside the enlarged poster.
"""

import argparse
from pathlib import Path

import style
from make_ayvae_comparisons import save_master
from PIL import Image, ImageChops

GOLD = (255, 185, 87)
WHITE = (251, 248, 241)
LIGHT = (224, 231, 242)
POSTER_SIZE = (896, 1152)
TEXT_PATCH = (89, 431, 239, 571)
FLOWER_PATCH = (403, 768, 567, 926)
FEATURES = (
    "SOTA image VAE",
    "Native joint RGBA upscaling",
    "Upscale to 16 MP with 2 GB VRAM",
    "11 VAE translators",
)
COLUMNS = (
    (132, ("FLUX.1", "FLUX.2", "Wan 2.1", "SDXL")),
    (249, ("SD 1.5", "SD 3.5", "KVAE-2D-3.0", "dinac3_96")),
    (414, ("MiniMax-H3-Image", "Qwen-Image 2.1", "Ming-Image 0.2")),
)


def poster(background: Image.Image) -> Image.Image:
    """Composite the heading, checklist and nested source names onto the sky."""
    if background.size != POSTER_SIZE:
        raise ValueError(f"Expected {POSTER_SIZE}, got {background.size}")
    image = background.convert("RGB")
    image.info.clear()
    text = style.Layer(*image.size)
    left = 58
    style.draw_mark(text, (left, 48), 32, WHITE, GOLD, 2, levels=2)
    text.text((left + 49, 64), "INTRODUCING", style.MONO_MEDIUM, 23, GOLD, "lm", tracking=3)
    title = "Steppe"
    text.text((left - 5, 199), title, style.DISPLAY, 130, WHITE, "ls", tracking=-3.9)
    version_x = left - 5 + style.text_width(title, style.DISPLAY, 130, -3.9) + 32
    text.text((version_x, 199), "2.0", style.DISPLAY, 130, GOLD, "ls", tracking=-3.9)
    for index, feature in enumerate(FEATURES):
        y = 264 + 47 * index
        text.line([(left + 2, y - 2), (left + 11, y + 7), (left + 28, y - 11)], GOLD, 4)
        text.text((left + 46, y), feature, style.SANS_MEDIUM, 32, WHITE, "lm", tracking=-0.65)
    for x, column in COLUMNS:
        for index, label in enumerate(column):
            text.text(
                (x, 452 + 33 * index), label, style.SANS_MEDIUM, 23, LIGHT, "lm", tracking=-0.26
            )
    text.line([(left + 50, 439), (left + 50, 563)], GOLD, 2, 0.8)
    layer = text.flatten()
    image.paste(layer, mask=layer.getchannel("A"))
    return image


def comparison(source: Image.Image, result: Image.Image) -> Image.Image:
    """Scale the poster once per branch. Crop after upscaling to give bicubic full context."""
    if source.size != POSTER_SIZE or result.size != tuple(4 * n for n in POSTER_SIZE):
        raise ValueError("This layout expects the full 896 × 1152 and 3584 × 4608 posters.")
    bicubic = source.resize(result.size, Image.Resampling.BICUBIC)
    image = Image.new("RGB", (2400, 1350), (10, 12, 17))
    image.paste(result.resize((1022, 1314), Image.Resampling.LANCZOS), (18, 18))
    art = style.Layer(*image.size)
    for box, y, height in ((TEXT_PATCH, 76, 612), (FLOWER_PATCH, 700, 632)):
        for x, branch in ((1058, bicubic), (1726, result)):
            region = branch.crop(tuple(p * 4 for p in box))
            image.paste(region.resize((656, height), Image.Resampling.LANCZOS), (x, y))
    for x, label, color in ((1386, "BICUBIC 4×", (213, 216, 224)), (2054, "STEPPE 4×", GOLD)):
        art.text((x, 42), label, style.MONO_MEDIUM, 30, color, "mm", tracking=1.6)
    layer = art.flatten()
    image.paste(layer, mask=layer.getchannel("A"))
    return image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("poster", "card"))
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    directory = args.directory
    source_path = directory / "steppe_poster.png"
    with Image.open(directory / "steppe_nightfall.png") as background:
        source = poster(background)
    if args.stage == "poster":
        source.save(source_path)
        return
    with Image.open(source_path) as saved:
        if ImageChops.difference(source, saved.convert("RGB")).getbbox():
            raise ValueError(
                "The poster has changed. Regenerate the input and run the 4× workflow."
            )
    with Image.open(directory / "steppe_poster_4x.png") as result:
        card = comparison(source, result.convert("RGB"))
    save_master(card, directory / "steppe_hero.png", directory / "steppe_hero_4x.json")
    card.save(
        directory / "steppe_hero.jpg", quality=95, subsampling=0, optimize=True, progressive=True
    )
    card.save(directory / "steppe_hero.webp", quality=95, method=6)
    mobile = Image.new("RGB", (1022, 1314 + 18 + 1022), (10, 12, 17))
    mobile.paste(card.crop((18, 18, 1040, 1332)), (0, 0))
    mobile.paste(
        card.crop((1058, 8, 2382, 1332)).resize((1022, 1022), Image.Resampling.LANCZOS), (0, 1332)
    )
    mobile.save(directory / "steppe_hero_mobile.webp", quality=95, method=6)


if __name__ == "__main__":
    main()
