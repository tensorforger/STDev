"""Package an interactive inspection of the same real central crop at five magnifications."""

import argparse
import base64
import hashlib
import json
import sys
from pathlib import Path

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY

sys.path.insert(0, str(Path(__file__).resolve().parent))
from zoom_summary import examples

ROOT = ANALYSIS_OUTPUTS_DIRECTORY / "ar13_recursive"
LABELS = {
    "native": "Native 1.x · 200M",
    "stock": "Stock 2.0 · 100M",
    "joint": "Joint · 100M pilot",
    "up83": "Released T · U0083",
    "up70": "Released T · U0070",
    "up87": "Released T · U0087",
    "pilot500": "Recursive · 500M pilot",
    "stock500": "Stock 2.0 · 500M",
    "stock20": "Stock 2.0 · 20M",
    "up154": "Run 0154 · 500M",
    "up155": "Run 0155 · 100M",
    "up158": "Run 0158 · 20M",
    "final20": "Recursive · 20M",
    "final100": "Recursive · 100M",
    "final500": "Recursive · 500M",
    "tuned100": "Updated T · Recursive 100M",
}


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build(folder: Path, labels: list[str], destination: Path, portable: bool) -> None:
    """Require matching inputs, noise seeds and crop geometry across comparisons."""

    def link(path: Path) -> str:
        if portable:
            return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()
        return path.relative_to(destination.parent).as_posix()

    items = {}
    shared = None
    for name in labels:
        current = folder / name
        record = json.loads((current / "scores.json").read_text())
        info = record["identity"]
        common = {k: v for k, v in info.items() if k not in ("spec", "files", "models", "stride")}
        if shared is None:
            shared = common
        if common != shared or info["spec"].split(":")[0] != name:
            raise ValueError(info)
        levels = {}
        for scale in (1, 2, 4, 8, 16):
            path = current / f"{scale}x.png"
            if digest(path) != record["hashes"][path.name]:
                raise ValueError(path)
            levels[str(scale)] = dict(path=link(path), **record["scores"][str(scale)])
        items[name] = dict(label=LABELS[name], models=info["models"], levels=levels)
    if len(items) < 2:
        raise ValueError("Supply at least two measured models")
    dataset = {
        "city": dict(
            reference=link(folder / "input.png"),
            meta=shared,
            cases=items,
            label="FLUX.2 · City at night, Axis 0720",
        )
    }
    if not portable:
        dataset.update(examples(["reference", "final"]))
    template = Path(__file__).with_name("zoom.html").read_text()
    payload = json.dumps(dataset, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    page = template.replace("__ZOOM_DATA__", payload.replace("<", "\\u003c"))
    pending = destination.with_suffix(".pending")
    pending.write_text(page)
    pending.replace(destination)
    print(destination, destination.stat().st_size, "bytes", len(dataset), "scenes", list(items))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", nargs="+", choices=LABELS)
    parser.add_argument("--portable", action="store_true")
    args = parser.parse_args()
    folder = ROOT / "zoom/flux2/0720"
    available = [k for k in LABELS if (folder / k / "scores.json").is_file()]
    labels = args.labels or available
    build(folder, labels, ROOT / "zoom.html", False)
    if args.portable:
        build(folder, labels, ROOT / "city_zoom_offline.html", True)


if __name__ == "__main__":
    main()
