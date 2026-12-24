"""Publish aligned real-image details, including the highest smooth-region color changes."""

import argparse
import base64
import json
import statistics
import struct
import sys
from pathlib import Path

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from viewer import validate_document, write

SOURCE = RESEARCH_DIRECTORY / "ar12_taiga"
OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga"
TEMPLATE = Path(__file__).with_name("photo.html")
NAMES = dict(h3="MiniMax-H3-Image", flux="FLUX.2")
EFFORTS = ("high", "medium", "low")


def panels(row: dict, folder: Path) -> tuple[list, dict]:
    """Recover native-scale RGB crops from the lossless inspection sheets."""
    names = list(row["scores"])
    regions = []
    sheets = {}
    for key in ("details", "max"):
        landmark = key == "details"
        side = 224 if landmark and row["megapixels"] == 4 else 160
        identifiers = (
            row["landmarks"]
            if landmark
            else {
                "Peak · " + name: (data["flat"]["x"], data["flat"]["y"])
                for name, data in row["scores"].items()
                if data["flat"]
            }
        )
        if not identifiers:
            continue
        binary = (folder / f"{row['name']}_{row['megapixels']}mp_{key}.png").read_bytes()
        height, width = 30 + side * len(identifiers), 120 + side * (1 + len(names))
        if binary[:8] != b"\x89PNG\r\n\x1a\n" or struct.unpack(">II", binary[16:24]) != (
            width,
            height,
        ):
            raise ValueError(row["name"])
        sheets[key] = "data:image/png;base64," + base64.b64encode(binary).decode("ascii")
        for index, (tag, (x, y)) in enumerate(identifiers.items()):
            regions.append(dict(tag=tag, x=x, y=y, key=key, side=side, start=30 + index * side))
    if not regions:
        raise ValueError("No visible regions")
    return regions, sheets


def read(preview: bool, masked: bool = False) -> tuple[dict, dict]:
    """Verify every full-resolution pair, package identity and source photograph digest."""
    stage = "preview" if preview else "selected"
    if masked:
        stage = "masked"
    data = dict(stage=stage, families={}, names=NAMES, mask_partial=masked)
    summary = {}
    identifiers = None
    if not preview:
        artifacts = json.loads((SOURCE / "artifacts.json").read_bytes())
    for key in NAMES:
        filename = SOURCE / f"photo_spots_{stage}_{key}.json"
        if preview and not filename.exists():
            continue
        report = json.loads(filename.read_bytes())
        if report.get("mask_partial", False) != masked:
            raise ValueError("Inconsistent boundary mode")
        rows = report["rows"]
        weights = report["weights"]
        if report["stage"] != stage or report["source"] != key or report["seed"] != 917:
            raise ValueError(filename)
        if not preview:
            if len(rows) != 12 or report["full_vs_tiles"] != 512:
                raise ValueError(filename)
            for level in EFFORTS:
                (matched,) = [
                    a
                    for a in artifacts
                    if a["kind"] == "decoder" and a["source"] == key and a["effort"] == level
                ]
                if matched["sha256"] != weights[level]["sha256"]:
                    raise ValueError(level)
        if key == "h3":
            student = weights["translator"]
            assert student["hff"] == 0.9 and student["seed"] == 4 and student["guidance"] == 1
        expected = ["stock"] + (["translator"] if key == "h3" else []) + list(EFFORTS)
        pairs = [(row["name"], row["megapixels"], row["rgb_sha256"]) for row in rows]
        if not pairs or len(set(pairs)) != len(pairs) or (identifiers and pairs != identifiers):
            raise ValueError("Mismatched photo pairs")
        identifiers = pairs
        directory = OUTPUT / "photo_spots" / stage / key
        for row in rows:
            if list(row["scores"]) != expected:
                raise ValueError(row["name"])
            row["regions"], row["sheets"] = panels(row, directory)
        data["families"][key] = dict(rows=rows, weights=weights)
        summary[key] = {}
        for size in (1, 4):
            group = [r for r in rows if r["megapixels"] == size]
            summary[key][size] = {}
            for method in expected:
                values = [r["scores"][method] for r in group]
                peaks = [r["flat"]["magnitude"] for r in values if r["flat"]]
                result = dict(
                    count=len(group),
                    psnr=statistics.mean(v["psnr"] for v in values),
                    color=statistics.mean(v["bias"] for v in values),
                    median_peak=statistics.median(peaks),
                    max_peak=max(peaks),
                    tail=statistics.mean(v["high_flat_fraction"] for v in values if v["flat"]),
                )
                if not preview and method in EFFORTS:
                    result["worst_tiled_mae"] = max(
                        item["tile_error"][method]["mae"] for item in group
                    )
                summary[key][size][method] = result
    if not identifiers:
        raise ValueError("Missing photo rows")
    return data, summary


def publish(preview: bool, copy: Path | None, masked: bool = False) -> None:
    """Make the inspection page self-contained and emit machine-readable comparisons."""
    data, summary = read(preview, masked)
    suffix = "_preview" if preview else ""
    name = "photo_spots" + suffix
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    document = TEMPLATE.read_text().replace("__TAIGA_DATA__", payload)
    validate_document(document)
    if preview:
        write(OUTPUT / (name + ".html"), document)
    else:
        write(OUTPUT / "photo_spots.js", "window.taigaPhotoData=" + payload + ";\n")
        local = (
            TEMPLATE.read_text()
            .replace(
                '<script id="data" type="application/json">__TAIGA_DATA__</script>',
                '<script src="photo_spots.js"></script>',
            )
            .replace('JSON.parse($("data").textContent)', "window.taigaPhotoData")
        )
        validate_document(local)
        write(OUTPUT / "photo_spots.html", local)
    write(OUTPUT / (name + ".json"), json.dumps(summary, indent=2, allow_nan=False) + "\n")
    if copy:
        write(copy, document)
    for source in summary:
        for size, stats in summary[source].items():
            print(
                source,
                size,
                {
                    key: [round(row[k], 3) for k in ("psnr", "median_peak", "max_peak")]
                    for key, row in stats.items()
                },
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--preview", action="store_true")
    modes.add_argument("--mask-partial", action="store_true")
    parser.add_argument("--copy", type=Path)
    args = parser.parse_args()
    publish(args.preview, args.copy, args.mask_partial)
