"""Build a one-page comparison of interchangeable decoder candidates and a measured ledger."""

import argparse
import csv
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from distill_eval import BASE, IMAGES, ROOT
from distill_panels import ACCENT, INK, NAMES, TEXT, label, page, save
from distill_summary import steppe
from response_controls import read, write_json

SIZES = ("1024x1024", "1920x1080", "3840x2160")


def records(source: str) -> dict:
    timing = read(ROOT / "timing" / (source + ".json"))
    rows = read(ROOT / "scores.json")
    assert timing["settings"]["batch"] == 1 and tuple(timing["sizes"]) == SIZES
    weights = timing["settings"]["weights"]
    ledger = {}
    for name, evidence in weights.items():
        scores = rows[name]
        assert evidence["encoder"] == weights[BASE]["encoder"]
        item = read(ROOT / "axis_jitter" / (name + ".json"))
        assert (
            evidence == item["weights"]
            and item["indices"] == read(ROOT / "axis_jitter" / (BASE + ".json"))["indices"]
        )
        assert evidence == read(ROOT / "preview" / name / "metrics.json")["evidence"]
        entry = dict(
            name=name,
            description=NAMES[name],
            encoder=evidence["encoder"],
            decoder=evidence["decoder"],
            checkpoint=evidence["weights"],
        )
        for field in (
            "decoder_parameters",
            "patch_fid",
            "psnr",
            "ms",
            "steppe_patch_fid",
            "dit_fid",
            "dit_kid",
            "dit_class_accuracy",
            "preview256_1",
            "preview256_30",
            "preview_change_30",
        ):
            if field in scores:
                entry[field] = scores[field]
        for size in SIZES:
            record = timing["sizes"][size][name]
            assert len(record["passes"]) == 5
            for key in ("mean", "p95", "peak_mib"):
                entry[size + "_" + key] = record[key]
        for field, value in item["results"].items():
            entry[field] = value["ratio"]
        ledger[name] = entry
    return ledger


def store(tag: str, values: dict) -> None:
    fields = list(dict.fromkeys(key for item in values.values() for key in item))
    path = ROOT / (tag + "-options.csv")
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(values.values())
    write_json(ROOT / (tag + "-options.json"), values)
    print(path, flush=True)


def options(tag: str, names: list[str], ledger: dict) -> None:
    assert names[0] == BASE and len(set(names)) == 4
    canvas, draw = page(
        1740,
        1192,
        "One local encoder, four decoder sizes",
        "Same 0133 codes   /   RTX 5090   /   Raw bf16 weights   /   Batch one   /   Full-resolution RGB   /   The last column prioritizes preview speed",
    )
    centers = [485 + 350 * i for i in range(4)]
    for x, name, role in zip(
        centers, names, ("Full quality", "Fast", "Compact", "Live preview"), strict=True
    ):
        draw.rounded_rectangle(
            (x - 166, 136, x + 166, 222),
            12,
            fill="#D9F0E9" if role in ("Fast", "Live preview") else "#E1EAF2",
        )
        label(draw, x, 162, role, 25, True, INK, "mm")
        label(draw, x, 199, name + "  ·  " + NAMES[name], 17, False, TEXT, "mm")
        with Image.open(steppe(name) / "images" / "0000.png") as original:
            assert original.size == (1024, 1024)
            canvas.paste(original.crop((359, 284, 691, 528)), (x - 166, 233))
    label(draw, 40, 318, "Steppe 2×", 24, True)
    label(draw, 40, 358, "Axis 0000", 21, False, TEXT)
    label(draw, 40, 395, "332 × 244 native crop", 19, False, TEXT)
    rows = (
        ("Decoder weights", "decoder_parameters", 1e-6, ".2f", " M"),
        ("1024² decode", "1024x1024_mean", 1, ".2f", " ms"),
        ("1920 × 1080 decode", "1920x1080_mean", 1, ".2f", " ms"),
        ("3840 × 2160 decode", "3840x2160_mean", 1, ".2f", " ms"),
        ("UHD working memory", "3840x2160_peak_mib", 1, ",.0f", " MiB"),
        ("Reconstruction pFID ↓", "patch_fid", 1, ".4f", ""),
        ("Steppe 2× pFID ↓", "steppe_patch_fid", 1, ".4f", ""),
        ("DiT FID ↓", "dit_fid", 1, ".2f", ""),
        ("Preview agreement ↑", "preview256_30", 1, ".2f", " dB"),
        ("8 px noise ratio", "jitter_8", 1, ".3f", ""),
    )
    for index, (title, key, scale, spec, suffix) in enumerate(rows):
        y = 521 + 52 * index
        if index % 2 == 0:
            draw.rounded_rectangle((30, y - 24, 1710, y + 24), 8, fill="#EAF0F5")
        label(draw, 44, y, title, 20, True, TEXT)
        for x, name in zip(centers, names, strict=True):
            entry = ledger[name]
            value = format(scale * entry[key], spec) + suffix if key in entry else "Reference"
            focus = key in ("1024x1024_mean", "steppe_patch_fid")
            label(draw, x, y, value, 24 if focus else 22, focus, ACCENT if focus else INK, "mm")
    notes = (
        "Times are median block means from five shuffled passes on one card. Peak memory excludes weights. Sampling, encoding and display are separate.",
        "Axis v1 1k patch FID uses photos at 1024². Steppe uses 30 Euler steps. DiT uses 3,925 Imagenette generations at 128². No HFF.",
        "Preview agreement compares final 256² Steppe thumbnails to the full renderer. The jitter test uses 128 Axis images. An 8 px ratio near 1 is desirable.",
    )
    for k, line in enumerate(notes):
        label(draw, 40, 1051 + 42 * k, line, 19, False, TEXT)
    IMAGES.mkdir(exist_ok=True, parents=True)
    save(canvas, tag + "-options")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("models", nargs=4, choices=list(NAMES))
    args = parser.parse_args()
    measured = records(args.tag)
    store(args.tag, measured)
    options(args.tag, args.models, measured)
