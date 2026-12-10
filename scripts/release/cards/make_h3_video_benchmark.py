"""Render the H3 video release benchmark from the STDev AR8 results."""

import argparse
from pathlib import Path

import style

# Sources: reports/h3_video/{pretrain,rf_distillation}.md and research/ar08_h3_video/log.md.
# Supplemental RTX 5090 profile: raw step 1090, four-step eager multistep_upscale on
# [1,24,7,16,16]. Pixel costs use the AR8 interpolation on contiguous float32 BCTHW inputs,
# 10 warmups and 100 synchronized calls. All peaks use measure_model_memory.
COLUMNS = (
    ("Steppe base", "30 Euler steps"),
    ("Steppe distilled", "4 Euler steps"),
    ("Trilinear", "Pixel baseline"),
    ("LBH-123-AI", "2D conv v1"),
    ("Bilinear", "Pixel baseline"),
    ("Full H3 VAE", "Target latents"),
    ("Tiny H3 VAE", "Target latents"),
)
GROUPS = (
    (0, 3, "Spatial + temporal upscale", "22 frames  ·  256 × 256  ·  12 fps"),
    (3, 5, "Spatial upscale", "39 frames  ·  256 × 256  ·  24 fps"),
    (5, 7, "Target reconstructions", "39 frames  ·  512 × 512  ·  24 fps"),
)
SECTIONS = (
    ("Distribution quality", (
        ("Patch FID", "↓", ("6.617", "7.548", "13.81", "12.94", "12.59", "1.40", "5.33")),
        ("Frame FID", "↓", ("8.61", "9.67", "13.98", "15.25", "12.43", "2.41", "6.93")),
        ("FVD", "↓", ("29.50", "36.23", "96.9", "62.8", "25.8", "3.1", "23.0")),
        ("High-motion FVD", "↓", ("125.10", "147.65", "317.5", "218.2", "62.1", "12.7", "76.5")),
    )),
    ("Reconstruction quality", (
        ("PSNR (dB)", "↑", ("25.71", "25.66", "26.53", "26.61", "28.80", "33.10", "28.57")),
        ("High-motion PSNR (dB)", "↑", ("21.42", "—", "21.81", "23.10", "25.36", "28.71", "25.05")),
        ("Low-res MSE (×10⁴)", "↓", ("22.24", "—", "15.12", "21.78", "12.73", "4.19", "12.52")),
        ("Color error (ΔE00)", "↓", ("3.28", "—", "2.68", "3.38", "2.50", "1.64", "2.89")),
        ("Temporal MSE (×10⁴)", "↓", ("47.785", "—", "41.7", "28.0", "19.8", "11.2", "20.2")),
        ("High-motion temporal MSE (×10⁴)", "↓", ("136.538", "—", "—", "—", "—", "—", "—")),
        ("Latent MSE", "↓", ("0.15631", "—", "n/a", "0.070", "n/a", "0", "0.087")),
    )),
    ("Inference cost", (
        ("Latency, p95 (ms)", "↓", ("1,060", "137.8", "0.29", "22.6", "0.15", "n/a", "n/a")),
        ("Peak VRAM (MiB)", "↓", ("1,406", "1,416", "147", "495", "118", "n/a", "n/a")),
    )),
)


def render(output: Path) -> None:
    card = style.Card(size=(2400, 1440))
    layer = card.overlay
    left, data_left, right = 64, 555, 2336
    column_width = (right - data_left) / len(COLUMNS)
    style.draw_background(card, step=80)
    style.draw_card_frame(card, inset=22)
    layer.text((left, 90), "H3 video upscaling benchmark", style.DISPLAY, 77, style.TEXT, "lm")
    style.draw_brand(layer, (right - 166, 70), size=37)
    layer.text((left + 3, 163), "AR8   /   1,000 held-out vk-50k clips   /   39 output frames per clip at 512 × 512 and 24 fps",
               style.SANS, 32, style.TEXT_DIM, "lm")

    top = 220
    for start, end, title, detail in GROUPS:
        x = data_left + start * column_width
        x_end = data_left + end * column_width
        center = (x + x_end) / 2
        accent = style.ACCENT if start == 0 else style.MUTED
        layer.rectangle((x + 2, top, x_end - 2, top + 102), fill=style.PANEL)
        layer.line([(x + 2, top), (x_end - 2, top)], accent, 3)
        layer.text((center, top + 36), title, style.SANS_SEMIBOLD, 30, style.TEXT, "mm")
        layer.text((center, top + 76), detail, style.SANS, 24, style.TEXT_DIM, "mm")
    layer.text((left + 16, top + 46), "Input per clip", style.SANS_MEDIUM, 29, style.TEXT_DIM, "lm")
    layer.text((left + 16, 362), "Method", style.SANS_MEDIUM, 29, style.TEXT_DIM, "lm")
    for index, (name, detail) in enumerate(COLUMNS):
        center = data_left + (index + 0.5) * column_width
        color = style.ACCENT if index < 2 else style.TEXT
        layer.text((center, 351), name, style.DISPLAY, 31, color, "mm")
        layer.text((center, 391), detail, style.SANS, 24, style.TEXT_DIM, "mm")

    y = 422
    for section, rows in SECTIONS:
        layer.rectangle((left, y, right, y + 44), fill=style.GRID)
        layer.text((left + 16, y + 22), section, style.SANS_SEMIBOLD, 26, style.TEXT, "lm")
        y += 44
        for label, direction, values in rows:
            layer.rectangle((left, y, right, y + 52), fill=style.PANEL)
            layer.line([(left, y + 52), (right, y + 52)], style.GRID, 1)
            layer.text((left + 16, y + 26), label, style.SANS_MEDIUM, 26, style.TEXT, "lm")
            layer.text((data_left - 24, y + 26), direction, style.SANS_MEDIUM, 29, style.TEXT_DIM, "mm")
            for index, value in enumerate(values):
                center = data_left + (index + 0.5) * column_width
                color = style.MUTED if value in ("—", "n/a") else style.TEXT
                layer.text((center, y + 26), value, style.MONO, 30, color, "mm")
            for start, _, _, _ in GROUPS:
                x = data_left + start * column_width
                layer.line([(x, y), (x, y + 52)], style.BORDER)
            y += 53

    notes = (
        "High-motion scores cover the 200 most active clips. Both target reconstructions use the full H3 decoder.   —  Unreported     n/a  Inapplicable",
        "Costs cover one clip on an RTX 5090 and exclude the VAE. Steppe latency uses compiled blocks, LBH uses eager FP16, and pixel interpolation uses FP32.",
        "Peak VRAM includes eager weights and activations. Steppe uses raw weights, null HFF and Euler sampling (base shift 2, distilled shift 1).",
    )
    for index, note in enumerate(notes):
        layer.text((left + 4, y + 39 + index * 40), note, style.SANS, 25, style.TEXT_DIM, "lm")
    output.parent.mkdir(parents=True, exist_ok=True)
    card.render().save(output, format="PNG")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Destination PNG")
    render(parser.parse_args().output)
