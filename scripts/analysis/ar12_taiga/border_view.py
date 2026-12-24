"""Bundle lossless edge strips and paired measurements for the partial-window diagnostic."""

import argparse
import base64
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from border_report import LABELS, OUTPUT, matched, report, values
from viewer import validate_document, write

TEMPLATE = Path(__file__).with_name("borders.html")
LEVELS = ("high", "medium")


def strips(path: Path, expected: str) -> dict:
    """Read two perpendicular, 96-pixel-wide strips without resampling."""
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(path)
    image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
    if image.shape != (1056, 1056, 3):
        raise ValueError(path)
    output = {}
    for key, region in (("bottom", image[-96:]), ("right", image[:, -96:])):
        ok, data = cv2.imencode(".png", region)
        if not ok or not np.array_equal(region, cv2.imdecode(data, cv2.IMREAD_COLOR)):
            raise ValueError("Strip differs from source")
        output[key] = "data:image/png;base64," + base64.b64encode(data).decode()
    return output


def collection(source: str, study: str) -> dict:
    """Generate one menu group for a fixed generator or a known-target control."""
    photos = study == "photos"
    data = []
    pairs = [(a, b) for a, b in matched(source, study) if (a["width"], a["height"]) == (1056, 1056)]
    for first, second in pairs:
        name = first["name"]
        files = {}
        stats = {}
        reference = "target" if photos else "stock"
        for old, item in ((True, first), (False, second)):
            if photos:
                folder = OUTPUT / "borders"
                folder = (folder if old else folder / "masked") / source / "1056x1056" / name
                hashes = item["files"]
            else:
                folder = OUTPUT / "generated" / ("selected" if old else "masked") / source / name
                hashes = item["trial"]["files"]
            if old:
                files["target"] = strips(folder / (reference + ".png"), hashes[reference])
            for level in LEVELS:
                key = ("before_" if old else "after_") + level
                files[key] = strips(folder / (level + ".png"), hashes[level])
                stats[key] = [item["scores"][level]["excess_16"][side] for side in (1, 3)]
        data.append(dict(name=name, files=files, stats=stats))
    averages = {}
    for key in LEVELS:
        for prefix, group in zip(("before_", "after_"), zip(*pairs, strict=True), strict=True):
            averages[prefix + key] = values(list(group), key).mean(0)[[1, 3]].tolist()
    return dict(averages=averages, rows=data)


def build() -> tuple[str, str]:
    """Encode the page for file URLs and Live Server."""
    data = {
        source: {study: collection(source, study) for study in ("draws", "photos")}
        for source in LABELS
    }
    text = json.dumps(
        {"data": data, "report": report()},
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).replace("<", "\\u003c")
    page = TEMPLATE.read_text().replace("__TAIGA_DATA__", text)
    validate_document(page)
    return page, text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--copy", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    document, payload = build()
    write(OUTPUT / "borders.js", "window.taigaBorderData=" + payload + ";\n")
    local = (
        TEMPLATE.read_text()
        .replace("<script>", '<script src="borders.js"></script>\n<script>', 1)
        .replace("__TAIGA_DATA__", "window.taigaBorderData")
    )
    validate_document(local)
    write(OUTPUT / "borders.html", local)
    if args.copy:
        write(args.copy, document)
    print("Border comparison", len(document))
