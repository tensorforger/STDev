"""Package the current viewer with an offline subset of the exact saved benchmark PNGs."""

import argparse
import base64
import hashlib
import json
import struct
import sys
import tempfile
import zipfile
from pathlib import Path

from stdev.paths import (
    BENCHMARK_DATA_DIRECTORY,
    BENCHMARK_OUTPUTS_DIRECTORY,
    RESEARCH_OUTPUTS_DIRECTORY,
)

sys.path.insert(0, str(Path(__file__).parent))
from viewer import BENCHMARK, OUTPUT, PHASE, TEMPLATE, validate_document, write

SAMPLES = (0, 18, 107, 203, 323, 484, 500, 641, 713, 805, 902, 995)


def content() -> dict:
    """Use the last complete snapshot, preserving its timestamp and all scored variants."""
    document = (OUTPUT / "taiga.html").read_text()
    payload = document.partition('<script id="data" type="application/json">')[2].partition(
        "</script>"
    )[0]
    return json.loads(payload)


def attach_checks(data: dict, archive: zipfile.ZipFile, hashes: list[str]) -> None:
    """Keep a compact subset of native generation draws and all inspected photo details."""
    from generated_view import document, images, read

    def put(name: str, binary: bytes, compress: bool = True) -> None:
        if name in archive.namelist() or Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(name)
        archive.writestr(
            name, binary, compress_type=zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED
        )
        hashes.append(hashlib.sha256(binary).hexdigest() + "  " + name)

    stage = data["samples"]["stage"]
    if stage not in ("preview", "selected"):
        raise ValueError(stage)
    preview = stage == "preview"
    suffix = "_preview" if preview else ""
    if data["spots"] != "photo_spots" + suffix:
        raise ValueError("The two galleries must use the same export stage")
    names = ("portrait", "type", "neon", "portrait_large")
    groups, _ = read(stage, ["flux", "h3"], require_all=not preview)
    keep = {}
    for source, group in groups.items():
        by_name = {row["name"]: row for row in group}
        keep[source] = [by_name[n] for n in names]
        if not preview:
            for level in ("high", "medium", "low"):
                (pack,) = [
                    record
                    for record in data["packages"]
                    if record["source"] == source and record["effort"] == level
                ]
                if pack["sha256"] != group[0]["weights"][level]["sha256"]:
                    raise ValueError("Inconsistent generated sample weights")
    if set(keep) != {"flux", "h3"}:
        raise ValueError("Missing generator")
    data["samples"]["counts"] = {source: len(rows) for source, rows in keep.items()}
    put("generated.html", document(keep, stage, dashboard=True).encode())
    for name in images(keep):
        put(name, (OUTPUT / name).read_bytes(), compress=False)
    for key in (data["spots"] + ".html", "taiga_generated_scores" + suffix + ".md"):
        put(key, (OUTPUT / key).read_bytes())
    if not preview:
        if data.get("borders"):
            for name in ("borders.html", "borders.js", "taiga_borders.md"):
                put(name, (OUTPUT / name).read_bytes())
        if data.get("tile_crops"):
            for name in ("tile_crops.html", "tile_crops.js", "taiga_tiles.md"):
                put(name, (OUTPUT / name).read_bytes())
        if (OUTPUT / "photo_spots.js").exists():
            put("photo_spots.js", (OUTPUT / "photo_spots.js").read_bytes())
        for item in data.get("examples", []):
            name = item["filename"]
            if Path(name).name != name or not name.endswith(".png"):
                raise ValueError(name)
            put(name, (OUTPUT / name).read_bytes(), compress=False)
        if data.get("outcomes"):
            put("taiga_outcomes.md", (OUTPUT / "taiga_outcomes.md").read_bytes())
        for name in ("taiga_scores.md", "taiga_training_path.md", "taiga_reliability.md"):
            put(name, (OUTPUT / name).read_bytes())
        for name in ("taiga_scales.md", "taiga_precision.md", "taiga_readouts.md"):
            if (OUTPUT / name).is_file():
                put(name, (OUTPUT / name).read_bytes())
    put(
        "README.txt",
        (
            "Open taiga.html after extracting the entire archive. No server is required.\n"
            "Use the comparison gallery for the linked Axis methods. The generated\n"
            "examples are a subset of the larger study reported in the Markdown file.\n"
            "Photo details are separate aspect-preserving checks on known images.\n"
            "Keep the images and generated directories beside the HTML files.\n"
        ).encode(),
    )


def add_gallery(
    data: dict,
    keys: list[str],
    samples: list[int],
    checks: bool = False,
    inline: bool = False,
) -> tuple[str, dict[str, Path]]:
    """Resolve methods against the same score ledger as the HTML and constrain all file paths."""
    rows = {record["key"]: record for record in data["rows"]}
    if not keys:
        choices = data["selections"]
        keys = [
            choices[family][level]
            for family in ("h3", "flux")
            for level in ("high", "medium", "low")
        ]
    if any(key not in rows or rows[key]["reference"] for key in keys):
        raise ValueError("Select existing Taiga score keys")
    paths = {}
    inputs = {"original": BENCHMARK_DATA_DIRECTORY / BENCHMARK / "ground_truth"}
    for family in ("h3", "flux"):
        subset = [k for k in keys if rows[k]["source"] == family]
        if not subset:
            continue
        baseline = family + "_stock"
        paths[baseline] = baseline
        inputs[baseline] = BENCHMARK_OUTPUTS_DIRECTORY / BENCHMARK / ("reference_" + baseline)
        for index, key in enumerate(subset):
            row = rows[key]
            name = row["name"]
            if not name.startswith("run_") or not name[4:].isdigit() or row["dataset"] != BENCHMARK:
                raise ValueError(key)
            root = RESEARCH_OUTPUTS_DIRECTORY / PHASE / name / "benchmark"
            folder = (root / row["variant"]).resolve(strict=True)
            if not folder.is_relative_to(root.resolve()):
                raise ValueError(folder)
            alias = f"{family}_{index:02d}_{name}"
            paths[key] = alias
            inputs[alias] = folder
    if len(inputs) != len(paths) + 1 or not paths:
        raise ValueError("Choose unique method keys")
    if not samples or len(set(samples)) != len(samples):
        raise ValueError("Select distinct examples")
    if not checks:
        data.pop("samples", None)
        data.pop("spots", None)
        data.pop("borders", None)
        data.pop("tile_crops", None)
        data.pop("examples", None)
    data["gallery"] = dict(paths=paths, samples=samples)
    if inline:
        data["gallery"]["images"] = {
            f"{name}/{index:04d}.png": "data:image/png;base64,"
            + base64.b64encode(read_sample(folder, index)).decode("ascii")
            for name, folder in inputs.items()
            for index in samples
        }
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    document = TEMPLATE.read_text().replace("__TAIGA_DATA__", payload)
    validate_document(document)
    return document, inputs


def read_sample(folder: Path, index: int) -> bytes:
    """Return the same checked full-resolution PNG bytes for both offline formats."""
    file = folder / f"{index:04d}.png"
    source = file.read_bytes()
    if source[:8] != b"\x89PNG\r\n\x1a\n" or struct.unpack(">II", source[16:24]) != (1024, 1024):
        raise ValueError(file)
    return source


def standalone(path: Path, keys: list[str], samples: list[int]) -> None:
    """Embed a few Axis comparisons and saved evidence without linking to local files."""
    data = content()
    for filename, title in (
        ("taiga_borders.md", "Edges"),
        ("taiga_tiles.md", "Tile tests"),
        ("taiga_reliability.md", "Difficult cases"),
        ("taiga_precision.md", "Tile precision"),
        ("taiga_scales.md", "Error by scale"),
        ("taiga_readouts.md", "Transfer"),
    ):
        source = OUTPUT / filename
        if source.is_file():
            data.setdefault("documents", []).append(
                dict(filename=filename, title=title, body=source.read_text())
            )
    document, folders = add_gallery(data, keys, samples, inline=True)
    write(path, document)
    print(path, len(samples) * len(folders), "images", path.stat().st_size, "bytes")


def package(path: Path, keys: list[str], samples: list[int], checks: bool = False) -> None:
    """Copy original PNG bytes unchanged, include a digest list and test the archive before publishing."""
    data = content()
    if checks and keys and data["samples"]["stage"] != "preview":
        raise ValueError("Use the selected Axis methods with the final galleries")
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        pending = Path(temp) / path.name
        hashes = []
        with zipfile.ZipFile(pending, "w") as archive:
            if checks:
                attach_checks(data, archive, hashes)
            document, folders = add_gallery(data, keys, samples, checks)
            html = document.encode()
            archive.writestr("taiga.html", html, compress_type=zipfile.ZIP_DEFLATED)
            hashes.append(hashlib.sha256(html).hexdigest() + "  taiga.html")
            for name, folder in folders.items():
                for index in samples:
                    source = read_sample(folder, index)
                    output = f"images/{name}/{index:04d}.png"
                    archive.writestr(output, source)
                    hashes.append(hashlib.sha256(source).hexdigest() + "  " + output)
            archive.writestr("SHA256SUMS", "\n".join(hashes) + "\n")
        with zipfile.ZipFile(pending) as archive:
            if archive.testzip() is not None or len(archive.namelist()) != len(hashes) + 1:
                raise ValueError(pending)
        pending.replace(path)
    print(path, len(hashes), "files", path.stat().st_size, "bytes")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--keys", nargs="+", default=[], help="Taiga row keys, defaults to the final selection"
    )
    parser.add_argument("--samples", nargs="+", type=int, choices=SAMPLES, default=list(SAMPLES))
    parser.add_argument("--name", default="taiga_gallery")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--inline",
        action="store_true",
        help="Embed Axis images in an HTML file, use --samples to limit its size",
    )
    modes.add_argument(
        "--with-checks",
        action="store_true",
        help="Include generated samples, photo details and full score tables",
    )
    args = parser.parse_args()
    if not args.name.replace("_", "").isalnum():
        parser.error("Choose a simple archive name")
    if args.inline:
        if args.name in ("taiga", "generated", "photo_spots", "borders", "tile_crops"):
            parser.error("Choose a name separate from the linked galleries")
        standalone(OUTPUT / (args.name + ".html"), args.keys, args.samples)
    else:
        package(OUTPUT / (args.name + ".zip"), args.keys, args.samples, args.with_checks)


if __name__ == "__main__":
    main()
