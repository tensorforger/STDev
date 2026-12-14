"""Show the paired and fixed-code results together for each of the four continuations."""

import csv
import sys
from pathlib import Path

from PIL import Image, ImageDraw

from stdev.paths import RESEARCH_OUTPUTS_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from response_controls import write_json
from response_panels import (
    BASE,
    BRICK,
    INK,
    MUTED,
    PAPER,
    ROOT,
    START,
    TEAL,
    TRIALS,
    font,
    read,
    save,
)

ORDER = ("flux2", BASE, START, *TRIALS)
COLUMNS = ("patch_fid", "psnr", "latency", "fixed", "paired", "generation", "own")
TITLES = ("Patch FID ↓", "PSNR ↑", "Decode ms ↓", "Fixed ↓", "Paired ↓", "Fixed ↓", "Own ↓")
DIGITS = (4, 3, 2, 4, 4, 2, 2)


def table() -> dict:
    with (ROOT.parent / "results_60min.csv").open("r") as stream:
        data = {r["name"]: r for r in csv.DictReader(stream)}
    fixed = read(ROOT / "steppe_summary.json")["summary"]
    matrix = read(ROOT / "matrix" / "summary.json")
    cross = read(ROOT / "cross_summary.json")
    baseline = (
        RESEARCH_OUTPUTS_DIRECTORY / "ar09_vae" / "steppe" / "flux2" / "benchmark" / "metrics.json"
    )
    values = {}
    for name in ORDER:
        row = data[name]
        entry = dict(
            patch_fid=float(row["patch_fid"]),
            psnr=float(row["psnr"]),
            latency=float(row["decode_latency_ms_mean"]),
            own=float(row["dit_fid_5min"]),
        )
        if name == "flux2":
            original = read(baseline)
            assert original["settings"]["minute"] == 120
            entry.update(fixed=None, generation=None, paired=original["quality"]["patch_fid"])
        else:
            encoder = name if name in TRIALS[1:] else BASE
            entry["fixed"] = fixed[name]["patch_fid"]
            entry["paired"] = (
                cross[name]["conditioned"]["patch_fid"] if name in cross else entry["fixed"]
            )
            entry["generation"] = matrix[BASE]["rows"][name]["fid"]
            assert abs(entry["own"] - matrix[encoder]["rows"][name]["fid"]) < 0.01
            if name in TRIALS:
                assert float(row["steppe_0133_paired_patch_fid"]) == entry["paired"]
        values[name] = entry
    write_json(ROOT / "overview.json", values)
    return values


def draw(values: dict) -> None:
    labels = (
        "FLUX.2 full",
        "0133    Local KVAE",
        "0141    Starting WiT",
        "0144    Frozen",
        "0145    Gradual",
        "0146    Gaussian",
        "0147    Four-step",
    )
    canvas = Image.new("RGB", (1760, 998), PAPER)
    pen = ImageDraw.Draw(canvas)
    pen.text((52, 40), "One more hour with the local WiT decoder", font=font(46, True), fill=INK)
    pen.text(
        (54, 115),
        "Axis v1 1k  /  1024² RGB  /  Posterior means  /  No HFF                                 Imagenette 128²  /  3,925 generations",
        font=font(24),
        fill=MUTED,
    )
    centers = (464, 642, 833, 1048, 1222, 1437, 1617)
    for start, end, title in (
        (367, 928, "Reconstruction"),
        (952, 1316, "Steppe 2×  ·  patch FID"),
        (1340, 1710, "DiT  ·  FID"),
    ):
        pen.rounded_rectangle((start, 181, end, 233), radius=8, fill="#dbe7ec")
        pen.text(((start + end) // 2, 207), title, anchor="mm", fill=INK, font=font(24, True))
    pen.text((58, 268), "Model", anchor="lm", font=font(23, True), fill=INK)
    for x, label in zip(centers, TITLES, strict=True):
        pen.text((x, 268), label, anchor="mm", font=font(22, True), fill=INK)
    best = {}
    for key in COLUMNS:
        best[key] = (max if key == "psnr" else min)(values[n][key] for n in TRIALS)
    for i, (name, label) in enumerate(zip(ORDER, labels, strict=True)):
        y = 330 + 60 * i + (23 if i >= 3 else 0)
        if i == 3:
            pen.line((52, y - 43, 1708, y - 43), fill="#8ea3b1", width=2)
        if i % 2 == 1:
            pen.rounded_rectangle((42, y - 28, 1718, y + 28), radius=6, fill="#eaf0f4")
        pen.text((58, y), label, fill=INK, anchor="lm", font=font(24, i >= 3))
        for x, key, n in zip(centers, COLUMNS, DIGITS, strict=True):
            point = values[name][key]
            winner = name in TRIALS and best[key] == point
            if winner:
                pen.rounded_rectangle((x - 79, y - 24, x + 79, y + 24), radius=8, fill="#cfebe4")
            text = "—" if point is None else f"{point:.{n}f}"
            pen.text((x, y), text, anchor="mm", font=font(24, winner), fill=TEAL if winner else INK)
    pen.text(
        (54, 785),
        "Green marks the best observed value among 0144–0147. The small gap between 0145 and 0146 on reconstruction is a tie in practice.",
        fill=TEAL,
        font=font(22),
    )
    pen.text(
        (54, 834),
        "Fixed columns reuse identical 0133 predictions. Paired Steppe changes the input encoder while keeping the 120-minute upscaler and 30 Euler steps.",
        fill=MUTED,
        font=font(21),
    )
    pen.text(
        (54, 874),
        "Each DiT uses 15,136 updates, EMA and 24 Euler steps. FLUX.2 uses its own downstream models. Batch-one timing on RTX 5090.",
        fill=MUTED,
        font=font(21),
    )
    pen.text(
        (54, 930),
        "For posterior sampling with 0145–0147, use the separate checkpoint with the restored variance projection.",
        fill=BRICK,
        font=font(22, True),
    )
    save(canvas, "overview.png")


if __name__ == "__main__":
    draw(table())
