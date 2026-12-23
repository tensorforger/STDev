"""Render the ComfyUI-Steppe README route map with the Steppe card type and palette."""

import argparse
from pathlib import Path

import style
from PIL import Image
from style import (
    ACCENT,
    BACKGROUND,
    MONO_MEDIUM,
    PANEL,
    SANS_MEDIUM,
    SANS_SEMIBOLD,
    TEXT,
    TEXT_DIM,
    Card,
    Color,
)

RGB = (110, 202, 223)
ALPHA = (216, 158, 238)
FLUX = (231, 178, 101)
WAN = (134, 206, 159)
H3 = (143, 166, 235)
SUB = (170, 178, 188)
WHITE = (234, 235, 236)
SURFACE = (21, 24, 29)
WIDTH = 2400
HEIGHT = 2078


def build() -> Image.Image:
    card = Card((WIDTH, HEIGHT))
    style.draw_background(card)
    pen = card.overlay

    def text(
        x: float,
        y: float,
        label: str,
        size: int = 35,
        color: Color = TEXT,
        align: str = "lm",
        font: str = SANS_MEDIUM,
    ) -> None:
        pen.text((x, y), label, font, size, color, align)

    def line(points: list[tuple[float, float]], color: Color, thin: bool = False) -> None:
        pen.line(points, color, 5 if thin else 8, dash=(14, 11) if thin else None)

    def stop(x: float, y: float, color: Color, radius: int = 11) -> None:
        pen.circle((x, y), radius, BACKGROUND, color, 5)

    def arrow(x: float, y: float, color: Color) -> None:
        pen.polygon([(x - 17, y - 13), (x + 3, y), (x - 17, y + 13)], color)

    def station(
        x: float, y: float, width: float, title: str, subtitle: str, color: Color, height: int = 120
    ) -> None:
        pen.rectangle(
            (x, y - height / 2, x + width, y + height / 2),
            outline=color,
            fill=SURFACE,
            width=2.5,
            radius=16,
        )
        size = min(36, round(36 * (width - 30) / style.text_width(title, SANS_SEMIBOLD, 36)))
        text(x + width / 2, y - 18, title, size, WHITE, "mm", SANS_SEMIBOLD)
        text(x + width / 2, y + 24, subtitle, 29, color, "mm")

    def version(y: int, name: str, label: str, description: str) -> None:
        pen.rectangle((54, y - 36, 183, y + 36), fill=ACCENT, radius=9)
        text(119, y, name, 39, BACKGROUND, "mm", MONO_MEDIUM)
        text(216, y, label, 46, TEXT, "lm", SANS_SEMIBOLD)
        text(2330, y, description, 32, TEXT_DIM, "rm")

    def columns(y: int, values: list[str]) -> None:
        for x, label in zip([75, 589, 1200, 1680, 2172], values, strict=True):
            text(x, y, label, 27, SUB, "lm", MONO_MEDIUM)
        pen.line([(60, y + 31), (2340, y + 31)], style.BORDER, 2)

    def input_row(y: int, name: str, color: Color) -> None:
        text(78, y, name, 34)
        line([(420, y), (493, y)], color)
        stop(420, y, color)

    def result(y: int, color: Color, label: str) -> None:
        arrow(2140, y, color)
        text(2172, y, label, 37, color, "lm", SANS_SEMIBOLD)

    def ayvae_route(row: int, color: Color, label: str) -> None:
        line([(493, row), (2130, row)], color)
        for x in [589, 1200, 1680]:
            arrow(x - 7, row, color)
        station(589, row, 410, "Translate to AyVAE", "100M  ·  1 or 4 steps", color)
        station(1200, row, 356, "Steppe-AyVAE", "2× per pass", ACCENT)
        station(1680, row, 356, "AyVAE Decode", "High / Medium / Low", color)
        result(row, color, label)
        line(
            [
                (1098, row),
                (1098, row - 95),
                (1128, row - 125),
                (1587, row - 125),
                (1617, row - 95),
                (1617, row),
            ],
            color,
            True,
        )
        stop(1098, row, color)
        stop(1617, row, color)
        text(1360, row - 156, "1×   /   decode directly", 29, color, "mm")

    pen.rectangle((32, 32, 2368, 1293), fill=PANEL, fill_alpha=0.77, radius=22)
    pen.rectangle((32, 1318, 2368, 1986), fill=PANEL, fill_alpha=0.77, radius=22)
    version(103, "2.0", "Images via AyVAE", "Choose the translator that matches the source VAE.")
    columns(190, ["INPUT", "CONVERT AT 1×", "UPSCALE", "DECODE", "SAVE"])
    y = 480
    line([(493, 273), (493, 753)], RGB)
    for index, name in enumerate(
        [
            "FLUX.2",
            "Wan 2.1 image",
            "MiniMax-H3-Image",
            "FLUX.1",
            "SDXL",
            "SD 1.5",
            "SD 3.5",
            "KVAE-2D-3.0 *",
            "dinac3_96 *",
        ]
    ):
        input_row(273 + 60 * index, name, RGB)
    ayvae_route(y, RGB, "RGB")
    text(1380, 604, "500M · 100M · 20M", 30, ACCENT, "mm")
    text(1380, 652, "Chain two passes for 4×", 29, SUB, "mm")
    text(1858, 604, "decode_alpha off", 29, RGB, "mm", MONO_MEDIUM)
    input_row(815, "RGB file", RGB)
    line([(493, 815), (1060, 815), (1098, 777), (1098, y)], RGB)
    arrow(582, 815, RGB)
    station(589, 815, 410, "AyVAE Encode", "Image only", RGB, 115)
    line([(72, 895), (1040, 895)], style.BORDER, True)
    y = 1064
    line([(493, y - 38), (493, y + 38)], ALPHA)
    input_row(y - 38, "Qwen-Image 2.1", ALPHA)
    input_row(y + 38, "Ming-Image 0.2", ALPHA)
    ayvae_route(y, ALPHA, "RGBA")
    text(1858, 1167, "decode_alpha on", 29, ALPHA, "mm", MONO_MEDIUM)
    text(1858, 1214, "Off for opaque RGB", 28, SUB, "mm")
    input_row(1213, "RGBA file", ALPHA)
    line([(493, 1213), (1060, 1213), (1098, 1175), (1098, y)], ALPHA)
    arrow(582, 1213, ALPHA)
    station(589, 1213, 410, "AyVAE Encode", "Image + mask", ALPHA, 115)
    text(1380, 1167, "500M · 100M · 20M", 30, ACCENT, "mm")
    text(1380, 1214, "Keep the alpha channel", 28, SUB, "mm")
    version(
        1386, "1.x", "Native upscalers", "For video, double spatial resolution, frame rate or both."
    )
    columns(1469, ["INPUT", "TRANSLATE", "UPSCALE", "DECODE", "SAVE"])
    input_row(1581, "MiniMax-H3-Image", FLUX)
    line([(493, 1581), (1030, 1581), (1097, 1648), (1097, 1675)], FLUX)
    station(589, 1581, 410, "H3 → FLUX.2", "200M translator", FLUX)
    arrow(582, 1581, FLUX)
    for row, name, color, title, subtitle, decoder, decoder_detail, output in [
        (
            1675,
            "FLUX.2",
            FLUX,
            "Steppe-Flux.2",
            "2× image",
            "FLUX.2 VAE",
            "Full / Small / TAEF2",
            "RGB",
        ),
        (
            1806,
            "Wan 2.1",
            WAN,
            "Steppe-Wan2.1",
            "2× image or video",
            "Wan 2.1 / Qwen",
            "Full / LightTAE",
            "RGB",
        ),
        (
            1928,
            "MiniMax-H3 video",
            H3,
            "Steppe-H3-Video",
            "2× video",
            "H3 video VAE",
            "Full / TAEH3",
            "RGB",
        ),
    ]:
        input_row(row, name, color)
        line([(493, row), (2132, row)], color)
        station(1200, row, 356, title, subtitle, color, 102)
        station(1680, row, 356, decoder, decoder_detail, color, 102)
        arrow(1193, row, color)
        arrow(1673, row, color)
        result(row, color, output)
    stop(1097, 1675, FLUX)
    line([(1030, 1581), (1080, 1531), (1580, 1531), (1617, 1568), (1617, 1675)], FLUX, True)
    stop(1030, 1581, FLUX, 9)
    stop(1617, 1675, FLUX, 10)
    text(1370, 1575, "1×   /   decode directly", 29, FLUX, "mm")
    style.draw_brand(pen, (65, 2019), 33)
    text(
        2335,
        2037,
        "* External encoder required.    Dashed lines skip the upscaler and preserve the original size.",
        30,
        SUB,
        "rm",
    )
    return card.render()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-directory", type=Path, required=True)
    arguments = parser.parse_args()
    arguments.output_directory.mkdir(parents=True, exist_ok=True)
    build().save(arguments.output_directory / "latent_routes.png", optimize=True)


if __name__ == "__main__":
    main()
