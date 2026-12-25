"""Collect local AR13 score tables and a fixed subset of unmodified inspection PNGs into one ZIP."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, EXPORTS_DIRECTORY

ROOT = ANALYSIS_OUTPUTS_DIRECTORY / "ar13_recursive"
FRAMES = {"0000", "0323", "0713", "0995"}
TEXTURE_EXAMPLES = {"0263", "0437", "0572"}


def page(name: str, key: str) -> tuple[str, list | dict]:
    """Find exactly one embedded JSON block without reinterpreting its text as HTML."""
    html = (ROOT / name).read_text()
    match = re.search(rf'<script [^>]*id="{key}"[^>]*>(.*?)</script>', html, re.S)
    if not match:
        raise ValueError((name, key))
    return html[: match.start(1)] + "__DATA__" + html[match.end(1) :], json.loads(match[1])


def encode(template: str, data: list | dict) -> bytes:
    block = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    if template.count("__DATA__") != 1:
        raise ValueError("Duplicate data marker")
    return template.replace("__DATA__", block.replace("<", "\\u003c")).encode()


def comparisons(files: set[str]) -> bytes:
    """Keep the common frames and three matched examples of difficult texture."""
    template, data = page("compare.html", "cases")
    selected = []
    for item in data:
        if item["dataset"] != "Axis" or item["factor"] not in (2, 4):
            continue
        if item["variant"] or item["calls"] > 1 or item["effort"] != "high":
            continue
        if item["method"] == "Research" and not (item["chosen"] or item["order"] == 0):
            continue
        if item["method"] == "Public" and not (
            item["source"] in ("flux2", "h3image")
            and item["size"] in (100, 200, 500)
            and (item["chosen"] or item["order"] <= 1)
        ):
            continue
        if not FRAMES <= set(item["frames"]):
            continue
        frames = FRAMES.copy()
        if item["method"] == "Research" and item["source"] == "flux2" and item["factor"] == 4:
            frames.update(TEXTURE_EXAMPLES.intersection(item["frames"]))
        for root in (item["root"], item["truth"]):
            files.update(f"{root}/{frame}.png" for frame in frames)
        selected.append(
            dict(item, frames={k: item["frames"][k] for k in sorted(frames)}, traces={})
        )
    if not any(item["chosen"] for item in selected):
        raise ValueError("No examples of the selected models")
    return encode(template, selected)


def zoom(files: set[str], preview: bool) -> bytes:
    template, data = page("zoom.html", "dataset")
    scene = data["city"]
    labels = ["native", "stock", "stock20", "stock500"]
    labels.extend(("up154", "up155", "up158") if preview else ("final500", "final100", "final20"))
    scene["cases"] = {key: scene["cases"][key] for key in labels}
    files.add(scene["reference"])
    for model in scene["cases"].values():
        files.update(level["path"] for level in model["levels"].values())
    return encode(template, {"city": scene})


def gallery(files: set[str], preview: bool) -> bytes:
    template, data = page("generated.html", "data")
    label = "candidate_1_100_trial5" if preview else "upscaler_1_100_final"
    keys = {(r["source"], r["name"], r["factor"]) for r in data if r["model"] == label}
    if not keys:
        raise ValueError("No generated comparisons")
    selected = [
        row
        for row in data
        if (row["source"], row["name"], row["factor"]) in keys
        and row["model"] in ("control_1_100", label)
    ]
    if len(selected) != len(keys) * 2:
        raise ValueError("Missing released model in the gallery")
    for item in selected:
        for folder in (Path(item["files"]), Path(item["files"]).parent / "native"):
            files.update(
                (folder / f"{k}.png").as_posix() for k in ("scene", "detail", "flat", "center")
            )
    return encode(template, selected)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    files = set()
    template, data = page("recursive.html", "results")
    data.update(center=[], registered=[], generated=True, zoom=True, comparison=True)
    payload = {
        "recursive.html": encode(template, data),
        "compare.html": comparisons(files),
        "zoom.html": zoom(files, args.preview),
        "generated.html": gallery(files, args.preview),
        "README.txt": (
            "Extract the full directory and open recursive.html. The tables use all measured images. "
            "The benchmark viewer contains four fixed Axis examples per included route. "
            "For fidelity regressions see Research, FLUX.2, 4x, 20M, Axis 0263, 0437 and 0572 when available. "
            "The zoom viewer follows the center of Axis 0720. Generated examples are compared with their native decode. "
            "These images are for internal visual review. Model files are separate.\n"
        ).encode(),
    }
    suffix = "_preview" if args.preview else ""
    target = EXPORTS_DIRECTORY / f"ar13_recursive_review{suffix}.zip"
    pending = target.with_suffix(".pending")
    with ZipFile(pending, "w") as archive:
        for name, content in payload.items():
            archive.writestr(name, content, compress_type=ZIP_DEFLATED)
        for path in sorted(files):
            source = (ROOT / path).resolve()
            if (
                not source.is_relative_to(ROOT.resolve())
                or source.suffix != ".png"
                or source.stat().st_size == 0
            ):
                raise ValueError(path)
            archive.write(source, path, compress_type=ZIP_STORED)
    with ZipFile(pending) as archive:
        if archive.testzip() is not None or set(archive.namelist()) != set(payload) | files:
            raise ValueError("Review archive failed verification")
    pending.replace(target)
    with target.open("rb") as stream:
        print(
            target,
            len(files),
            target.stat().st_size,
            hashlib.file_digest(stream, "sha256").hexdigest(),
        )


if __name__ == "__main__":
    main()
