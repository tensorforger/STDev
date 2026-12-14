"""Show AR10 measurements side by side with their external reference and no combined score."""

import argparse
import re
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
from compare import ACCENT, BACKGROUND, DESTINATION, INK, MUTED, font
from summary import EXPERIMENTS, describe

COLUMNS = (
    (
        "Native layers",
        (
            ("FID ↓", "composite_fid", 3),
            ("LPIPS ↓", "native_composite_lpips", 4),
            ("Text Dice ↑", "strokes_text_128_all_thin_dice", 3),
            ("α edge ↓", "native_edge_mae", 4),
        ),
    ),
    (
        "Opacity",
        (
            ("Smooth ↓", "translucency_native_smooth_pooled_mae", 4),
            ("AIM ↓", "aim_transparent_alpha_mae", 4),
            ("Noise ↓", "response_noise_10_native_alpha_change", 4),
        ),
    ),
    (
        "Opaque photos",
        (
            ("Axis FID ↓", "axis_patch_fid", 4),
            ("PSNR ↑", "axis_psnr", 2),
        ),
    ),
    (
        "DiT • FID",
        (
            ("Layers ↓", "layers_fid", 2),
            ("Photos ↓", "photo_fid", 2),
        ),
    ),
    ("Decode", (("ms ↓", "decode_ms", 1),)),
)
PANEL = "#1C3041"
HIGHLIGHT = "#244943"
EXTERNAL = "#29324c"
WARM = "#f6c67e"
LABEL_WIDTH = 444
CELL = 117
LINE = 48
TOP = 196


def variant(row: dict) -> str:
    if row["name"] == "ming":
        return "Ming Image"
    split = row["config_SPLIT"]
    extra = row["config_EXTRA"]
    base = "32 + " + str(extra) if split else "Shared " + str(row["channels"])
    if row["name"] == "0028":
        return base + "    Two unmodified copies"
    if row.get("config_TEACHER"):
        return (
            base + "    " + str(row["config_ARCHITECTURE"]) + " from " + str(row["config_TEACHER"])
        )
    if row.get("config_PROJECTION"):
        kind = "Nonlinear maps" if row["config_NONLINEAR"] else "Linear maps"
        if row.get("config_CURVE"):
            kind += " · curve"
        if row.get("config_PROJECTION_RATE"):
            kind = "Faster projections"
        if row.get("config_BASIS") == "uniform":
            kind = "Decoder sensitivity"
        return base + "    " + kind
    if row.get("config_BASIS"):
        if row["name"] == "0029":
            return base + "    Tune gray copy"
        if row.get("config_TRUNK_DIVISOR"):
            return base + "    Gray, 1/" + str(row["config_TRUNK_DIVISOR"]) + " width"
        return base + "    Gray, direct"
    if row["name"] in ("0024", "0025", "0026", "0027", "0015"):
        return base + "    Small independent"
    perceptual = {"none": "L1", "rga": "RGA", "aaa": "AAA", "composite": "Render"}.get(
        row["config_PERCEPTUAL"], ""
    )
    special = {
        "0007": "RGA · seed 1",
        "0008": "RGA · no Gram",
        "0009": "Render · no Gram",
        "0011": "L1 · smooth base",
    }
    tag = special.get(row["name"], perceptual)
    if row.get("config_FROZEN"):
        tag += " · frozen"
    flow = {"read": "C→α", "write": "α→C", "both": "both"}
    for k, letter in [("ENCODER_FLOW", "E"), ("DECODER_FLOW", "D")]:
        mode = row.get("config_" + k, "none")
        if mode in flow:
            tag += " · " + letter + " " + flow[mode]
    return base + "    " + tag


def plot(names: list[str], tag: str, overrides: dict, separate: bool = False) -> Path:
    rows = [describe(name)[0] for name in names]
    columns = COLUMNS
    if separate:
        columns = tuple(
            ("RGBA DiT • FID", (("Layers ↓", "layers_fid", 2), ("Masks ↓", "layers_alpha_fid", 2)))
            if group == "DiT • FID"
            else (group, items)
            for group, items in COLUMNS
        )
    widths = sum(len(items) for _, items in columns)
    width = LABEL_WIDTH + CELL * widths + 34
    footer = TOP + LINE * len(rows)
    canvas = Image.new("RGB", (width, footer + 177), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (34, 20), "AR10     /     Transparency, color and generation", font=font(32, True), fill=INK
    )
    draw.text(
        (36, 75),
        "Raw bf16 posterior means    •    1,024 held-out native layers across four backgrounds    •    Axis v1 1k    •    One RTX 5090 per run",
        font=font(19),
        fill=MUTED,
    )
    for i, row in enumerate(rows):
        y = TOP + i * LINE
        control = row["name"] == "ming"
        draw.rectangle(
            (30, y, width - 29, y + LINE - 2),
            fill=EXTERNAL if control else PANEL if i % 2 else "#152534",
        )
        draw.text(
            (43, y + LINE // 2),
            row["name"].upper(),
            font=font(19, True),
            anchor="lm",
            fill=WARM if control else ACCENT,
        )
        legend = overrides.get(row["name"], variant(row))
        size = 18
        while size > 12 and draw.textlength(legend, font=font(size)) > 250:
            size -= 1
        assert draw.textlength(legend, font=font(size)) <= 250, legend
        draw.text((126, y + LINE // 2), legend, font=font(size), anchor="lm", fill=INK)
        minutes = row.get("config_SECONDS", 0) // 60
        if minutes:
            draw.text(
                (LABEL_WIDTH - 12, y + LINE // 2),
                str(minutes) + "m",
                font=font(16),
                anchor="rm",
                fill=MUTED,
            )
    draw.text((38, 169), "Run", font=font(17, True), fill=MUTED)
    draw.text((126, 169), "Representation and loss", font=font(17, True), fill=MUTED)
    x = LABEL_WIDTH
    for label, items in columns:
        right = x + CELL * len(items)
        draw.line((x + 4, 149, right - 4, 149), fill=ACCENT, width=2)
        draw.line((x, 160, x, footer - 2), fill="#436073", width=1)
        draw.text(((x + right) / 2, 128), label, anchor="mm", font=font(19, True), fill=ACCENT)
        for title, metric, precision in items:
            draw.text((x + CELL // 2, 173), title, anchor="mm", font=font(16, True), fill=MUTED)
            values = [r[metric] for r in rows if r.get(metric) is not None and r["name"] != "ming"]
            best = (max(values) if "↑" in title else min(values)) if values else None
            for i, row in enumerate(rows):
                v = row.get(metric)
                y = TOP + i * LINE
                value = "—" if v is None else f"{v:.{precision}f}"
                highlight = (
                    v is not None
                    and best is not None
                    and row["name"] != "ming"
                    and round(v, precision) == round(best, precision)
                )
                if highlight:
                    draw.rectangle((x + 3, y + 3, x + CELL - 3, y + LINE - 5), fill=HIGHLIGHT)
                draw.text(
                    (x + CELL / 2, y + LINE // 2),
                    value,
                    anchor="mm",
                    font=font(19, highlight),
                    fill=ACCENT
                    if highlight
                    else WARM
                    if row["name"] == "ming"
                    else INK
                    if v is not None
                    else MUTED,
                )
            x += CELL
    notes = [
        "Green marks the best displayed AR10 value per column. Gold marks the external reference. Differences smaller than training variation can be ties.",
        "Text Dice measures fine strokes at 50% opacity. Smooth is pixel-weighted interior alpha MAE. AIM covers 34 held-out transparent object mattes.",
        "Noise is the mean change in native alpha after 10% latent jitter. Decode uses a 1024² image, batch one. Dashes mark unavailable measurements.",
        "DiT uses 15,136 updates per VAE and task, 128² outputs, seed 910, EMA and 24 Euler steps without guidance. C means color, E encoder and D decoder.",
    ]
    if separate:
        reference = describe("0133")[0]
        notes[-1] = (
            "RGBA DiT at 15,136 updates, 128², seed 910, EMA, 24 Euler steps, no guidance or HFF. "
            f"RGB alone with 0133 scored {reference['photo_fid']:.2f} FID on Imagenette."
        )
    for i, note in enumerate(notes):
        draw.text((36, footer + 20 + 34 * i), note, font=font(18), fill=MUTED)
    DESTINATION.mkdir(exist_ok=True, parents=True)
    file = DESTINATION / (tag + ".png")
    canvas.save(file)
    return file


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*")
    parser.add_argument("--label", action="append", default=[])
    parser.add_argument("--separate", action="store_true")
    parser.add_argument("--tag", default="overview")
    args = parser.parse_args()
    assert re.fullmatch(r"[a-z0-9_-]+", args.tag)
    names = args.names or ["ming"] + sorted(
        path.parent.parent.name[-4:] for path in EXPERIMENTS.glob("run_????/benchmark/metrics.json")
    )
    assert all(re.fullmatch(r"[0-9]{4}|ming", n) for n in names)
    print(plot(names, args.tag, dict(x.split("=", 1) for x in args.label), args.separate))


if __name__ == "__main__":
    main()
