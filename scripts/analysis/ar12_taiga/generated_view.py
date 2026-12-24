"""Assemble a local gallery, an optional self-contained sample, and lossless image archives."""

import argparse
import base64
import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

from stdev.paths import ANALYSIS_OUTPUTS_DIRECTORY, RESEARCH_DIRECTORY

sys.path.insert(0, str(Path(__file__).parent))
from generated_cross import CROSS, EXTRA, PROMPTS
from generated_detail import measure
from generated_inputs import ROOT, SUITE, completed
from grain_prompts import PAIRS
from viewer import validate_document, write

OUTPUT = ANALYSIS_OUTPUTS_DIRECTORY / "ar12_taiga"
PHASE = RESEARCH_DIRECTORY / "ar12_taiga"
TEMPLATE = Path(__file__).with_name("generated.html")
LEVELS = ("stock", "high", "medium", "low")


def landmarks(source: str, trial: dict) -> list[dict]:
    """Return human-selected regions in original generator coordinates."""
    locations = json.loads(TEMPLATE.with_name("landmarks.json").read_bytes())
    items = []
    for label, x, y, zoom, note in locations[source].get(trial["name"], []):
        if not (
            0 <= x < trial["width"]
            and 0 <= y < trial["height"]
            and zoom in (1, 2, 4, 8)
            and label
            and note
        ):
            raise ValueError((trial["name"], label))
        items.append(dict(label=label, x=x, y=y, zoom=zoom, note=note))
    return items


def read(
    stage: str,
    sources: list[str],
    require_all: bool,
    with_cross: bool = False,
    with_grain: bool = False,
) -> tuple[dict, dict]:
    """Accept complete per-scene ledgers only, checking image and sampler identifiers."""
    groups = {}
    ledger = {}
    for source in sources:
        group = []
        raw = []
        captions = {scene.prompt: scene.name for scene in PROMPTS}
        grain = tuple(new for _, new in PAIRS) if with_grain else ()
        for scene in SUITE + (EXTRA if with_cross else ()) + grain:
            base = ROOT / stage / source / scene.name
            filename = base / "review.json"
            if not filename.exists() and not require_all:
                continue
            row = json.loads(filename.read_bytes())
            settings = row["settings"]
            trial = settings["trial"]
            if trial != completed(source, scene) or settings["stage"] != stage:
                raise ValueError(filename)
            if raw and settings["weights"] != raw[-1]["settings"]["weights"]:
                raise ValueError("Different decoders used for the same generator")
            checks = {level + suffix for level in LEVELS for suffix in ("", "_mean")}
            if settings["repeat"]:
                checks.update(("high_repeat", "medium_repeat"))
            if checks != row["files"].keys():
                raise ValueError((checks, row["files"].keys()))
            for key, sha in row["files"].items():
                png = base / (key + ".png")
                if hashlib.sha256(png.read_bytes()).hexdigest() != sha:
                    raise ValueError(png)
            measure(base, row)
            raw.append(row)
            group.append(
                dict(
                    **{k: trial[k] for k in ("width", "height", "steps", "prompt", "name")},
                    base=base.relative_to(OUTPUT).as_posix() + "/",
                    generator_seed=trial["seed"],
                    landmarks=landmarks(source, trial),
                    crossed="portrait_plain"
                    if scene in grain
                    else captions[scene.prompt]
                    if with_cross and scene in CROSS
                    else None,
                    extra=scene in EXTRA or scene in grain,
                    **{k: settings[k] for k in ("seed", "second_seed", "weights", "repeat")},
                    reprojection_rms=row["reprojection_rms"],
                    efforts=row["efforts"],
                )
            )
        if group:
            groups[source] = group
            ledger[source] = raw
    if not groups:
        raise ValueError("No full four-way reconstructions")
    return groups, ledger


def shared_spots(samples: dict) -> dict:
    """Offer a jump only when both original scenes are in the supplied gallery."""
    records = {}
    for source, entries in samples.items():
        names = {r["name"] for r in entries if r["crossed"] and r["crossed"] != "portrait_plain"}
        path = PHASE / f"imprint_{source}.json"
        if len(names) != len(CROSS) or not path.exists():
            continue
        for study in json.loads(path.read_bytes()):
            if not study.get("shared"):
                continue
            for pair in study["shared"].values():
                for key in ("matched", "different"):
                    found = pair[key]
                    if {found["scene_a"], found["scene_b"]} - names or (
                        found["seed_a"] == found["seed_b"]
                    ) != (key == "matched"):
                        raise ValueError("Invalid spot pair")
            records.setdefault(source, {})[study["size"]] = study["shared"]
    return records


def document(samples: dict, stage: str, inline: dict | None = None, dashboard: bool = False) -> str:
    """Keep data inside a script literal without introducing any HTML end tags."""
    payload = json.dumps(
        dict(
            stage=stage,
            samples=samples,
            dashboard=dashboard,
            inline=inline,
            shared=shared_spots(samples),
        ),
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).replace("<", "\\u003c")
    html = TEMPLATE.read_text().replace("__TAIGA_DATA__", payload)
    validate_document(html)
    return html


def images(samples: dict) -> list[str]:
    return [
        row["base"] + key + suffix + ".png"
        for group in samples.values()
        for row in group
        for key in LEVELS
        for suffix in (
            ("", "_mean", "_repeat")
            if row["repeat"] and key in ("high", "medium")
            else ("", "_mean")
        )
    ]


def inline_view(samples: dict, stage: str, target: Path, names: list[str] | None) -> None:
    """Include selected images without network requests or a local server."""
    selected = {
        source: [r for r in rows if not names or r["name"] in names]
        for source, rows in samples.items()
    }
    if not all(selected.values()):
        raise ValueError(names)
    binary = {
        k: "data:image/png;base64," + base64.b64encode((OUTPUT / k).read_bytes()).decode("ascii")
        for k in images(selected)
    }
    write(target, document(selected, stage, binary))
    print("Embedded", len(binary), "PNGs in", target, flush=True)


def bundle(samples: dict, stage: str, target: Path) -> None:
    """Supply original images and a file-protocol-compatible gallery in one directory."""
    temporary = target.with_suffix(".part")
    with ZipFile(temporary, "w", compression=ZIP_STORED) as archive:
        archive.writestr("taiga/generated.html", document(samples, stage))
        for key in images(samples):
            archive.write(OUTPUT / key, "taiga/" + key)
        for group in samples.values():
            for row in group:
                filename = row["base"] + "review.json"
                archive.write(OUTPUT / filename, "taiga/" + filename)
    with ZipFile(temporary, "r") as archive:
        if archive.testzip() is not None:
            raise ValueError("Broken image archive")
    temporary.replace(target)
    print(target, target.stat().st_size, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument(
        "--with-cross", action="store_true", help="Include the additional matched seed study"
    )
    parser.add_argument(
        "--with-grain",
        action="store_true",
        help="Include matched captions omitting the grain request",
    )
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--sources", nargs="+", choices=("h3", "flux"), default=["flux", "h3"])
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--inline", type=Path)
    parser.add_argument("--scenes", nargs="+")
    args = parser.parse_args()
    stage = "preview" if args.preview else "selected"
    if args.with_cross and args.preview:
        parser.error("Use the full selected set for the crossed seed comparisons")
    if args.with_grain and not args.with_cross:
        parser.error("Add --with-cross to compare the original captions")
    samples, ledger = read(
        stage,
        args.sources,
        require_all=not args.preview,
        with_cross=args.with_cross,
        with_grain=args.with_grain,
    )
    if args.publish:
        if not args.preview and set(samples) != {"flux", "h3"}:
            raise ValueError("Publish both final families together")
        if args.with_cross:
            stop = len(SUITE) + len(EXTRA)
            if args.with_grain:
                variants = {k: rows[stop:] for k, rows in ledger.items()}
                if any(len(v) != len(PAIRS) for v in variants.values()):
                    raise ValueError("Incomplete portrait contrast")
                write(
                    PHASE / "generated_grain.json",
                    json.dumps(
                        dict(stage=stage, rows=variants),
                        indent=2,
                        ensure_ascii=False,
                        allow_nan=False,
                    )
                    + "\n",
                )
            extra = {k: rows[len(SUITE) : stop] for k, rows in ledger.items()}
            if not all(len(group) == len(EXTRA) for group in extra.values()):
                raise ValueError("Incomplete crossed seed check")
            write(
                PHASE / "generated_cross.json",
                json.dumps(
                    dict(stage=stage, rows=extra), indent=2, ensure_ascii=False, allow_nan=False
                )
                + "\n",
            )
        data = dict(stage=stage, rows={k: rows[: len(SUITE)] for k, rows in ledger.items()})
        write(
            PHASE / ("generated_preview.json" if args.preview else "generated.json"),
            json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        )
        write(OUTPUT / "generated.html", document(samples, stage, dashboard=True))
        index = dict(stage=stage, counts={source: len(group) for source, group in samples.items()})
        write(OUTPUT / "generated_index.json", json.dumps(index, indent=2) + "\n")
        print("Viewer", OUTPUT / "generated.html")
    if args.inline:
        inline_view(samples, stage, args.inline, args.scenes)
    if args.bundle:
        bundle(samples, stage, args.bundle)
    print({key: len(value) for key, value in samples.items()})


if __name__ == "__main__":
    main()
