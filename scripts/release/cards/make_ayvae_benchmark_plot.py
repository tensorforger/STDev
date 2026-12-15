"""
AyVAE benchmark card: decode time (log) against roundtrip patch FID (log, lower is better, drawn upwards) of all image
VAEs of the Axis v1 1k roundtrip suite (`scripts/benchmarks/vae_roundtrip.py --vae all --speed`). AyVAE decoders in
the accent color with their curve, the other VAEs grey, a dashed FLUX.2 reference level.

Run: python scripts/release/cards/make_ayvae_benchmark_plot.py --output-directory ../AyVAE-2D/assets
     [--results-directory outputs/benchmarks/vae_roundtrip_axis_v1_1k_suite]
"""

import json
import math
from pathlib import Path

import style
from make_benchmark_plot import Entry
from PIL import Image
from style import Card

RESULTS_DIRECTORY = style.STDEV_ROOT / "outputs" / "benchmarks" / "vae_roundtrip_axis_v1_1k_suite"

PADDING = 32
FOOTER_HEIGHT = 64
LABEL_SIZE = 21
VALUE_SIZE = 15
LABEL_BLOCK_HEIGHT = 48

ENTRIES = (
    Entry("steppe_teacher", "AyVAE high · teacher", True, (22, 0), "l", "middle"),
    Entry("steppe_wit", "AyVAE medium · WiT", True, (20, 8), "l", "below"),
    Entry("steppe_preview", "AyVAE low · preview", True, (22, 0), "l", "middle"),
    Entry("flux2", "FLUX.2", False, (20, 4), "l", "below"),
    Entry("flux2_small", "FLUX.2 small decoder", False, (-20, 0), "r", "middle"),
    Entry("flux_1", "FLUX.1", False, (20, 0), "l", "middle"),
    Entry("taef2", "FLUX.2 tiny (TAEF2)", False, (22, 0), "l", "middle"),
    Entry("sd_3_5", "SD 3.5", False, (-20, 0), "r", "middle"),
    Entry("qwen_image_2_1_texture_fix", "Qwen-Image 2.1 texture-fix", False, (20, 0), "l", "middle"),
    Entry("kvae_image_3_0", "KVAE-2D-3.0", False, (20, 0), "l", "middle"),
    Entry("sdxl", "SDXL", False, (-20, 0), "r", "middle"),
    Entry("wan_2_1", "Wan 2.1", False, (-18, -6), "r", "above"),
    Entry("qwen_image_2_1", "Qwen-Image 2.1", False, (20, 0), "l", "middle"),
    Entry("minimax_h3_image", "MiniMax-H3-Image", False, (-18, 6), "r", "below"),
    Entry("ming_image", "Ming-Image 0.2", False, (20, 0), "l", "middle"),
)
CURVE_KEYS = ("steppe_preview", "steppe_wit", "steppe_teacher")
DECODE_RANGE = (0.2, 700.0)
FID_RANGE = (0.24, 4.6)
DECODE_TICKS = (0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500)
FID_TICKS = (0.3, 0.5, 0.7, 1, 1.5, 2, 3, 4)


class LogAxes:
    """log-log mapping of (decode ms, patch FID) into a plot box; lower FID is drawn higher"""

    def __init__(self, box: style.Box) -> None:
        self.box = box

    def x(self, milliseconds: float) -> float:
        left, _, right, _ = self.box
        low, high = (math.log10(value) for value in DECODE_RANGE)
        return left + (math.log10(milliseconds) - low) / (high - low) * (right - left)

    def y(self, fid: float) -> float:
        _, top, _, bottom = self.box
        low, high = (math.log10(value) for value in FID_RANGE)
        return top + (math.log10(fid) - low) / (high - low) * (bottom - top)

    def point(self, milliseconds: float, fid: float) -> style.Point:
        return (self.x(milliseconds), self.y(fid))


def load_metrics(results_directory: Path) -> dict[str, dict[str, float]]:
    """returns: per VAE key, patch_fid and decode_ms"""
    metrics = {}
    for entry in ENTRIES:
        result = json.loads((results_directory / entry.key / "metrics.json").read_text())
        metrics[entry.key] = {
            "patch_fid": result["quality"]["patch_fid"],
            "decode_ms": result["speed"]["decode"]["latency_ms_mean"],
        }
    return metrics


def format_milliseconds(milliseconds: float) -> str:
    return f"{milliseconds:.1f} ms" if milliseconds < 10 else f"{milliseconds:.0f} ms"


def build(results_directory: Path) -> Image.Image:
    metrics = load_metrics(results_directory)
    card = Card()
    style.draw_background(card)
    overlay = card.overlay

    plot_box = (
        PADDING + 70,
        PADDING + 44,
        card.width - PADDING - 24,
        card.height - FOOTER_HEIGHT - 48,
    )
    axes = LogAxes(plot_box)
    left, top, right, bottom = plot_box
    overlay.rectangle((left, top, right, bottom), fill=style.BACKGROUND, fill_alpha=0.65)
    for tick in DECODE_TICKS:
        x = axes.x(tick)
        overlay.line([(x, top), (x, bottom)], style.GRID, dash=(5, 6))
        overlay.text((x, bottom + 12), f"{tick:g} ms", style.MONO, 16, style.MUTED, "mt")
    for tick in FID_TICKS:
        y = axes.y(tick)
        overlay.line([(left, y), (right, y)], style.GRID, dash=(5, 6))
        overlay.text((left - 14, y), f"{tick:g}", style.MONO, 16, style.MUTED, "rm")
    overlay.rectangle((left, top, right, bottom), outline=style.BORDER)
    overlay.text(
        (right, top - 12), "DECODE TIME  →  slower", style.MONO_MEDIUM, 15, style.MUTED, "rd", tracking=1.5
    )
    overlay.text(
        (left, top - 12),
        "ROUNDTRIP PATCH FID  ·  lower is better  ↑",
        style.MONO_MEDIUM,
        15,
        style.MUTED,
        "ld",
        tracking=1.5,
    )

    flux2_fid = metrics["flux2"]["patch_fid"]
    overlay.line([(left, axes.y(flux2_fid)), (right, axes.y(flux2_fid))], style.OTHER, 1, 0.5)
    overlay.text((right - 14, axes.y(flux2_fid) - 8), "FLUX.2 level", style.MONO, 15, style.MUTED, "rd")

    curve = [axes.point(metrics[key]["decode_ms"], metrics[key]["patch_fid"]) for key in CURVE_KEYS]
    overlay.line(curve, style.ACCENT, 2.0, 0.8)

    for entry in ENTRIES:
        values = metrics[entry.key]
        x, y = axes.point(values["decode_ms"], values["patch_fid"])
        if entry.ours:
            overlay.circle((x, y), 12, fill=style.ACCENT, alpha=0.18)
            overlay.circle((x, y), 6.5, fill=style.ACCENT)
        else:
            overlay.rectangle((x - 6, y - 6, x + 6, y + 6), fill=style.BACKGROUND)
            overlay.rectangle((x - 6, y - 6, x + 6, y + 6), outline=style.OTHER, width=1.5)
        block_x = x + entry.offset[0]
        block_top = {
            "above": y + entry.offset[1] - LABEL_BLOCK_HEIGHT,
            "below": y + entry.offset[1],
            "middle": y + entry.offset[1] - LABEL_BLOCK_HEIGHT / 2,
        }[entry.vertical]
        color = style.TEXT if entry.ours else style.TEXT_DIM
        label_font = style.SANS_MEDIUM if entry.ours else style.SANS
        overlay.text((block_x, block_top), entry.label, label_font, LABEL_SIZE, color, entry.horizontal + "t")
        value_text = f"{values['patch_fid']:.2f}  ·  {format_milliseconds(values['decode_ms'])}"
        overlay.text(
            (block_x, block_top + LABEL_BLOCK_HEIGHT),
            value_text,
            style.MONO,
            VALUE_SIZE,
            style.ACCENT if entry.ours else style.MUTED,
            entry.horizontal + "d",
        )

    teacher, wit = metrics["steppe_teacher"], metrics["steppe_wit"]
    callouts = (
        (axes.x(1.0), axes.y(0.33), f"−{(1 - teacher['patch_fid'] / flux2_fid) * 100:.0f}%", "patch FID vs FLUX.2, high"),
        (
            axes.x(12.0),
            axes.y(1.0),
            f"{metrics['flux2']['decode_ms'] / wit['decode_ms']:.0f}× faster",
            f"decode than FLUX.2, medium, −{(1 - wit['patch_fid'] / flux2_fid) * 100:.0f}% patch FID",
        ),
    )
    for x, y, headline, caption in callouts:
        overlay.text((x, y), headline, style.DISPLAY_MEDIUM, 44, style.ACCENT, "ls")
        overlay.text((x, y + 14), caption, style.SANS, 18, style.TEXT_DIM, "lt")

    legend_x, legend_y = left + 30, bottom - 34
    overlay.circle((legend_x, legend_y), 6.5, fill=style.ACCENT)
    overlay.text((legend_x + 20, legend_y), "AyVAE", style.SANS_MEDIUM, 19, style.TEXT, "lm")
    other_x = legend_x + 20 + style.text_width("AyVAE", style.SANS_MEDIUM, 19) + 36
    overlay.rectangle((other_x - 6, legend_y - 6, other_x + 6, legend_y + 6), outline=style.OTHER, width=1.5)
    overlay.text((other_x + 18, legend_y), "other image VAEs", style.SANS, 19, style.TEXT_DIM, "lm")

    footer_y = card.height - FOOTER_HEIGHT / 2
    brand_right = style.draw_brand(overlay, (PADDING, footer_y - 10), 20)
    overlay.text(
        (brand_right + 28, footer_y),
        "VAE roundtrip (encode → decode), 1000 Axis-V1 photos at 1024² (CC BY 4.0)   ·   patch FID on native 256 px tiles"
        "   ·   decode: batch 1, eager bf16, RTX 5090   ·   RGBA VAEs scored on RGB",
        style.MONO,
        15,
        style.MUTED,
        "lm",
    )
    return card.render()


def main() -> None:
    parser = style.standard_arguments(__doc__)
    parser.add_argument("--results-directory", type=Path, default=RESULTS_DIRECTORY)
    arguments = parser.parse_args()
    style.save_card(build(arguments.results_directory), arguments.output_directory, "ayvae_benchmark_plot")


if __name__ == "__main__":
    main()
