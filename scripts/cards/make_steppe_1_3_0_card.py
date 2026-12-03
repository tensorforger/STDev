"""
ComfyUI-Steppe 1.3.0 card: peak activation memory and latency of the 1-step 200M models in 1.2.0, 1.3.0 and 1.3.0 with
the compile option (numbers from the ComfyUI-Steppe README, RTX 5090). Bars of a row are scaled to its 1.2.0 value.

Run: python scripts/cards/make_steppe_1_3_0_card.py [--output-directory dev/cards_preview/out]
"""

from dataclasses import dataclass

import style
from PIL import Image
from style import Card

PADDING = 32
FOOTER_HEIGHT = 64
LABEL_WIDTH = 500
COLUMN_GAP = 72
TEXT_RESERVE = 280
BAR_HEIGHT = 38
BAR_GAP = 12


@dataclass(frozen=True)
class Scenario:
    title: str
    detail: str
    memory_gb: tuple[float, float]
    latency_ms: tuple[float, float, float]


SCENARIOS = (
    Scenario("FLUX.2 VAE", "image, 1024 → 2048", (1.14, 0.38), (213, 181, 142)),
    Scenario("FLUX.2 VAE", "image, 2048 → 4096", (4.58, 0.72), (821, 727, 610)),
    Scenario("Wan 2.1", "image, 2048 → 4096", (4.92, 0.72), (748, 646, 539)),
    Scenario(
        "Wan 2.1 video", "81 frames 480x832 → 161 frames 960x1664", (8.51, 1.12), (3650, 2980, 2570)
    ),
)
VERSIONS = ("1.2.0", "1.3.0", "1.3.0 + compile")
FOOTER = (
    "1-step 200M models, RTX 5090   ·   memory: peak activation memory without the model weights (0.4 GB)"
    "   ·   bars scaled to the 1.2.0 value of each row"
)


def format_latency(milliseconds: float) -> str:
    return f"{milliseconds / 1000:.2f} s" if milliseconds >= 1000 else f"{milliseconds:.0f} ms"


def draw_bar(
    card: Card,
    left: float,
    center_y: float,
    length: float,
    version: int,
    value_text: str,
    change: float | None,
) -> None:
    overlay = card.overlay
    box = (left, center_y - BAR_HEIGHT / 2, left + length, center_y + BAR_HEIGHT / 2)
    if version == 0:
        overlay.rectangle(box, fill=style.OTHER, fill_alpha=0.55, radius=4)
    elif version == 1:
        overlay.rectangle(box, fill=style.ACCENT, radius=4)
    else:
        overlay.rectangle(box, fill=style.ACCENT, fill_alpha=0.3, radius=4)
        overlay.rectangle(box, outline=style.ACCENT, width=1.5, radius=4)
    ours = version > 0
    value_font = style.MONO_MEDIUM if ours else style.MONO
    value_x = left + length + 14
    overlay.text(
        (value_x, center_y),
        value_text,
        value_font,
        22,
        style.TEXT if ours else style.TEXT_DIM,
        "lm",
    )
    if change is not None:
        change_x = value_x + style.text_width(value_text, value_font, 22) + 14
        overlay.text(
            (change_x, center_y),
            f"{change * 100:+.0f}%".replace("-", "−"),
            style.MONO,
            17,
            style.ACCENT,
            "lm",
        )


def draw_legend(card: Card, left: float, center_y: float) -> None:
    overlay = card.overlay
    x = left
    for version, name in enumerate(VERSIONS):
        box = (x, center_y - 9, x + 28, center_y + 9)
        if version == 0:
            overlay.rectangle(box, fill=style.OTHER, fill_alpha=0.55, radius=3)
        elif version == 1:
            overlay.rectangle(box, fill=style.ACCENT, radius=3)
        else:
            overlay.rectangle(box, fill=style.ACCENT, fill_alpha=0.3, radius=3)
            overlay.rectangle(box, outline=style.ACCENT, width=1.5, radius=3)
        color = style.TEXT if version else style.TEXT_DIM
        overlay.text((x + 40, center_y), name, style.SANS_MEDIUM, 20, color, "lm")
        x += 40 + style.text_width(name, style.SANS_MEDIUM, 20) + 40


def build() -> Image.Image:
    card = Card()
    style.draw_background(card)
    overlay = card.overlay
    top = PADDING + 150
    bottom = card.height - FOOTER_HEIGHT - 40
    left = PADDING + 24 + LABEL_WIDTH
    right = card.width - PADDING - 24
    column_width = (right - left - COLUMN_GAP) / 2
    row_height = (bottom - top) / len(SCENARIOS)
    bar_area = column_width - TEXT_RESERVE
    panel = (PADDING, PADDING, card.width - PADDING, bottom + 16)
    overlay.rectangle(panel, fill=style.BACKGROUND, fill_alpha=0.65)
    overlay.rectangle(panel, outline=style.BORDER)

    overlay.text(
        (PADDING + 24, PADDING + 40),
        "ComfyUI-Steppe 1.3.0  ·  low VRAM and speed update",
        style.DISPLAY_MEDIUM,
        34,
        style.TEXT,
        "lm",
    )
    legend_width = (
        sum(40 + style.text_width(name, style.SANS_MEDIUM, 20) + 40 for name in VERSIONS) - 40
    )
    draw_legend(card, card.width - PADDING - 24 - legend_width, PADDING + 40)

    memory_left = left
    latency_left = left + column_width + COLUMN_GAP
    for column_left, title, note in (
        (memory_left, "PEAK ACTIVATION MEMORY", "lower is better ↓"),
        (latency_left, "LATENCY", "lower is better ↓"),
    ):
        overlay.text(
            (column_left, PADDING + 104),
            title,
            style.MONO_MEDIUM,
            19,
            style.TEXT,
            "lm",
            tracking=1.5,
        )
        overlay.text(
            (column_left + style.text_width(title, style.MONO_MEDIUM, 19, 1.5) + 20, PADDING + 104),
            note,
            style.MONO,
            15,
            style.MUTED,
            "lm",
        )
        overlay.line([(column_left, top - 8), (column_left, bottom)], style.BORDER, 1.5)

    for row, scenario in enumerate(SCENARIOS):
        row_top = top + row * row_height
        center_y = row_top + row_height / 2
        if row:
            overlay.line([(PADDING + 24, row_top), (right, row_top)], style.GRID, dash=(5, 6))
        overlay.text(
            (PADDING + 24, center_y - 4), scenario.title, style.SANS_MEDIUM, 30, style.TEXT, "ld"
        )
        overlay.text(
            (PADDING + 24, center_y + 6), scenario.detail, style.MONO, 16, style.MUTED, "lt"
        )

        memory_old = scenario.memory_gb[0]
        for version, value in enumerate(scenario.memory_gb):
            draw_bar(
                card,
                memory_left + 14,
                center_y + (version - 0.5) * (BAR_HEIGHT + BAR_GAP),
                bar_area * value / memory_old,
                version,
                f"{value:.2f} GB",
                value / memory_old - 1 if version else None,
            )

        latency_old = scenario.latency_ms[0]
        for version, value in enumerate(scenario.latency_ms):
            draw_bar(
                card,
                latency_left + 14,
                center_y + (version - 1) * (BAR_HEIGHT + BAR_GAP),
                bar_area * value / latency_old,
                version,
                format_latency(value),
                value / latency_old - 1 if version else None,
            )

    footer_y = card.height - FOOTER_HEIGHT / 2
    brand_right = style.draw_brand(overlay, (PADDING, footer_y - 10), 20)
    overlay.text((brand_right + 28, footer_y), FOOTER, style.MONO, 15, style.MUTED, "lm")
    return card.render()


def main() -> None:
    parser = style.standard_arguments(__doc__)
    arguments = parser.parse_args()
    style.save_card(build(), arguments.output_directory, "steppe_1_3_0_vram_speed")


if __name__ == "__main__":
    main()
